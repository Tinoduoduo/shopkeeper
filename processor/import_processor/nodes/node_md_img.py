import base64
import re
from mimetypes import guess_type
from pathlib import Path
from langchain.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from minio.deleteobjects import DeleteObject

from common.config.lm_config import lm_config
from common.config.minio_config import minio_config
from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState
from utils.clients.minio_utils import get_minio_client
from utils.lm.lm_utils import get_llm_client
from utils.load_prompt import load_prompt
from utils.rate_limit_utils import apply_api_rate_limit
from utils.task_utils import add_running_task, add_done_task

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}


def is_supported_image(filename: str) -> bool:
    """
    判断文件是否为MinIO支持的图片格式（后缀不区分大小写）
    :param filename: 文件名（含后缀）
    :return: 支持返回True，否则False
    """
    filename = Path(filename)
    return filename.suffix.lower() in IMAGE_EXTENSIONS


@step_log("validate_get_data")
def validate_get_data(state):
    # 从状态中获取数据
    md_path = state.get("md_path")

    # 判断状态中md_path是否存在
    if not md_path:
        logger.error("md_path变量为空!")
        raise ValueError("md_path变量为空!")

    md_path_obj = Path(md_path)

    # 判断md_path指向的文件是否存在并且判断是否是文件
    if not md_path_obj.is_file():
        logger.error(f"{md_path_obj}不存在!")
        raise FileNotFoundError(f"{md_path_obj}不存在!")

    md_content = md_path_obj.read_text(encoding="utf-8")

    # 获取存放md图片的目录
    md_images_dir_obj = md_path_obj.parent / "images"
    return md_content, md_path_obj, md_images_dir_obj


@step_log("scan_images")
def scan_images(md_content, md_images_dir_obj):
    # 定义一个列表用于接收返回的数据
    image_info_list = []

    # 遍历图片目录下的所有图片对象
    for image_path_obj in md_images_dir_obj.iterdir():
        image_name = image_path_obj.name
        image_path = str(image_path_obj)

        # 使用正则到md_content中去找图片的match对象
        rep = re.compile(r"!\[.*?\]\(.*?" + re.escape(image_name) + r".*?\)")
        search_match = rep.search(md_content)

        # 判断该图片是否被md_content所引用
        if not search_match:
            logger.warning(f"{image_name}没有被md_content引用,跳过,直接下一次!!")
            continue

        # 找到被引用图片在md_content中开始和结束的下标
        start = search_match.start()
        end = search_match.end()

        pre_content = md_content[max(start - 100, 0):start]
        post_content = md_content[end:min(end + 100, len(md_content))]
        logger.debug(
            f"{image_name}在md_content被引用,引用的位置:{start}:{end},截取的上文:{pre_content} , 下文:{post_content}")

        image_info_list.append(
            (image_name, image_path, (pre_content, post_content))
        )

    logger.info(f"所有图片的上下文信息已经识别完毕,数量为:{len(image_info_list)}")
    return image_info_list


@step_log("image_summary")
def image_summary(image_info_list, stem):
    # 定义一个字典用于接收返回的数据
    image_summary_dict = dict()

    # 创建模型对象
    vl_model = get_llm_client(model=lm_config.vl_model)

    # 对图片列表进行遍历
    for image_name, image_path, image_content in image_info_list:
        # 封装HumanMessage
        # image_url = "https://upload.wikimedia.org/wikipedia/commons/thumb/d/dd/Gfp-wisconsin-madison-the-nature-boardwalk.jpg/2560px-Gfp-wisconsin-madison-the-nature-boardwalk.jpg"

        image_data = base64.b64encode(Path(image_path).read_bytes()).decode("utf-8")

        # 获取图片的文字描述
        prompt_text = load_prompt("image_summary", root_folder=stem, image_content=image_content)

        message = HumanMessage(
            content=[
                {"type": "text", "text": prompt_text},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data: {guess_type(image_name)[0]};base64,{image_data}"},
                },
            ]
        )

        # 封装调用链
        chain = vl_model | StrOutputParser()

        # 对rpm请求进行限制
        apply_api_rate_limit(max_requests=30000)

        # 调用视觉模型生成图片摘要
        image_summary = chain.invoke([message])

        image_summary_dict[image_name] = image_summary
        logger.debug(f"完成:{image_name}的视觉识别,对应的含义:{image_summary}")
    return image_summary_dict


@step_log("upload_images_get_url")
def upload_images_get_url(image_info_list, stem):
    # 创建minio_client
    minio_client = get_minio_client()

    # 定义一个字典用于接收返回的数据
    image_url_dict = dict()

    # 查看对应路径下所有的图片
    objects = minio_client.list_objects(
        bucket_name=minio_config.bucket_name,
        prefix=f"{minio_config.minio_img_dir[1:]}/{stem}",
        recursive=True,
    )
    for obj in objects:
        print(obj)

    # 在向指定目录上传图片之前，先删除指定目录已有数据，防止已有数据对新上传的内容造成污染
    delete_obj_list = [DeleteObject(obj.object_name) for obj in objects]

    errors = minio_client.remove_objects(
        bucket_name=minio_config.bucket_name,
        delete_object_list=delete_obj_list
    )

    for error in errors:
        logger.warning(f"删除图片出现问题:{error}")

    # 上传文件对象
    # 需要遍历每一张图片
    for image_name, image_path, _ in image_info_list:
        try:
            minio_client.fput_object(
                bucket_name=minio_config.bucket_name,
                object_name=f"{minio_config.minio_img_dir}/{stem}/{image_name}",
                file_path=image_path,
                content_type=guess_type(image_path)[0]
            )
            image_url = f"http://{minio_config.endpoint}/{minio_config.bucket_name}{minio_config.minio_img_dir}/{stem}/{image_name}"

            image_url_dict[image_name] = image_url
            logger.debug(f"{image_name}已经完成上传,对应的地址为:{image_url}")

        except Exception as e:
            logger.warning(f"{image_name}上传失败,跳过,继续下一张图片传递!!")

    return image_url_dict


@step_log("md_content_repalce")
def md_content_image_replace(md_content, image_url_dict, image_summary_dict):
    # 对图片遍历获得摘要以及网络地址
    for image_name, image_summary in image_summary_dict.items():
        image_url = image_url_dict[image_name]
        rep = re.compile(r"\!\[.*?\]\(.*?" + re.escape(image_name) + r".*?\)")
        md_content = rep.sub(lambda _: f"![{image_summary}]({image_url})", md_content)
        logger.debug(f"已经完成:{image_name}图片的替换,替换入的描述:{image_summary},替换的地址:{image_url}")

    return md_content


@step_log("backup_new_md_content")
def backup_new_md_content(md_content_new, md_path_obj):
    # 在内存中创建一个新的对象
    md_path_obj_new:Path = md_path_obj.with_name(f"{md_path_obj.stem}_new.md")

    md_path_obj_new.write_text(md_content_new, encoding="utf-8")
    logger.info(f"已经将新的md_content内容备份到:{str(md_path_obj_new)}")
    return md_path_obj_new


@node_log("node_md_img")
def node_md_img(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 图片处理 (node_md_img)
    """
    # 1.添加当前节点到运行中列表
    add_running_task(state.get("task_id"), "node_md_img")

    # 2.从状态读取数据并进行数据校验
    md_content, md_path_obj, md_images_dir_obj = validate_get_data(state)

    # 3.获取图片信息 ---> list[(图片名, 图片目录,(上文, 下文))]
    # 判断图片目录是否存在以及图片目录是否存在图片
    if (not md_images_dir_obj.is_dir()) or (len(list(md_images_dir_obj.iterdir())) == 0):
        logger.info(f"{md_path_obj}对应的md,没有图片内容,无需后续处理,直接跳出!!")
        add_done_task(state.get("task_id"), "node_md_img")
        return state

    image_info_list = scan_images(md_content, md_images_dir_obj)

    # 4.调用视觉模型获取图片摘要信息 ---> dict{图片名1: 摘要信息1, 图片名2: 摘要信息2...}
    image_summary_dict = image_summary(image_info_list, md_path_obj.stem)

    # 5.将图片上传到minio服务器上并获取网络地址 ---> dict{图片名1: 网络地址1, 图片名2: 网络地址2...}
    image_url_dict = upload_images_get_url(image_info_list, md_path_obj.stem)

    # 6.将获取到的摘要信息和网络地址替换到md文档中
    md_content_new = md_content_image_replace(md_content, image_url_dict, image_summary_dict)

    # 7.将更新后的md文件持久化到硬盘上
    md_path_obj_new = backup_new_md_content(md_content_new, md_path_obj)

    # 8.更新状态
    state["md_path"] = str(md_path_obj_new)
    state["md_content"] = md_content_new

    # 9.添加当前节点到已完成列表
    add_done_task(state.get("task_id"), "node_md_img")
    return state


if __name__ == "__main__":
    """本地测试入口：单独运行该文件时，执行MD图片处理全流程测试"""
    from utils.path_util import PROJECT_ROOT

    logger.info(f"本地测试 - 项目根目录：{PROJECT_ROOT}")

    # 测试MD文件路径（需手动将测试文件放入对应目录）
    test_md_name = PROJECT_ROOT / "output" / "hak180产品安全手册" / "hak180产品安全手册.md"

    # 校验测试文件是否存在
    if not test_md_name.is_file():
        logger.error(f"本地测试 - 测试文件不存在：{test_md_name}")
        logger.info("请检查文件路径，或手动将测试MD文件放入项目根目录的output目录下")
    else:
        # 构造测试状态对象，模拟流程入参
        test_state = {
            "md_path": test_md_name,
            "task_id": "test_task_123456",
            "md_content": ""
        }
        logger.info("开始本地测试 - MD图片处理全流程")
        # 执行核心处理流程
        result_state = node_md_img(test_state)
        logger.info(f"本地测试完成 - 处理结果状态：{result_state}")
