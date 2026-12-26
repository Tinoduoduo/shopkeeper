import shutil
import sys
import time
from pathlib import Path
import requests
from common.config.mineru_config import mineru_config
from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState, create_default_state
from utils.path_util import PROJECT_ROOT
from utils.task_utils import add_running_task, add_done_task


@step_log("validate_get_data")
def validate_get_data(state):
    pdf_path = state.get("pdf_path")
    local_dir = state.get("local_dir")

    if not pdf_path:
        logger.error("pdf_path的值为空,无法读取文件,直接抛出异常!")
        raise ValueError("pdf_path的值为空,无法读取文件,直接抛出异常!")

    if not local_dir:
        logger.warning(f"没有传入local_dir地址,给与默认值!")
        local_dir = PROJECT_ROOT / "output"
        state["local_dir"] = str(local_dir)

    pdf_path_obj = Path(pdf_path)
    local_dir_obj = Path(local_dir)

    if not pdf_path_obj.is_file():
        logger.error(f"pdf_path:{pdf_path_obj},不存在或者不是一个文件!")
        raise ValueError(f"pdf_path:{pdf_path_obj},不存在或者不是一个文件!")

    if not local_dir_obj.is_dir():
        logger.warning(f"local_dir:{local_dir_obj}不存在，或者不是文件夹,我们主动创建!")
        local_dir_obj.mkdir(parents=True, exist_ok=True)

    return pdf_path_obj, local_dir_obj


@step_log("upload_and_poll")
def upload_and_poll(pdf_path_obj):
    # -------申请上传地址-------
    if (not mineru_config.api_key) or (not mineru_config.base_url):
        logger.error("minerU配置错误,请检查minerU配置!")
        raise ValueError("minerU配置错误,请检查minerU配置!")

    token = mineru_config.api_key
    url = f"{mineru_config.base_url}/file-urls/batch"
    header = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}"
    }
    data = {
        "files": [
            {"name": pdf_path_obj.name, "data_id": pdf_path_obj.stem}
        ],
        "model_version": "vlm"
    }

    # 向服务器发出post请求上传地址
    http_response = requests.post(url, json=data, headers=header)

    # 服务器响应状态码
    http_response_status_code = http_response.status_code

    if http_response_status_code != 200:
        logger.error(f"申请上传地址失败,返回状态码为:{http_response_status_code},请检查minerU配置!")
        raise RuntimeError(f"申请上传地址失败,返回状态码为:{http_response_status_code},请检查minerU配置!")

    # 响应成功后的数据
    http_response_dict = http_response.json()
    http_response_dict_code = http_response_dict.get("code")
    http_response_dict_msg = http_response_dict.get("msg")

    if http_response_dict_code != 0:
        logger.error(
            f"申请地址网络状态成功!但是业务失败!错误码:{http_response_dict_code},失败信息:{http_response_dict_msg}")
        raise RuntimeError(
            f"申请地址网络状态成功!但是业务失败!错误码:{http_response_dict_code},失败信息:{http_response_dict_msg}")

    batch_id = http_response_dict.get("data").get("batch_id")
    file_urls = http_response_dict.get("data").get("file_urls")

    if not batch_id:
        logger.error("没有批量操作标识")
        raise RuntimeError("没有批量操作标识")

    if not file_urls:
        logger.error("没有申请到上传地址")
        raise RuntimeError("没有申请到上传地址")

    file_upload_url = file_urls[0]
    logger.info(f">>>申请地址成功{file_upload_url}>>>")

    # -------上传文件-------
    # 获取文件数据
    upload_file_data = pdf_path_obj.read_bytes()
    # 在代理模式下，纯净版上传文件，没有额外参数
    with requests.session() as session:
        session.trust_env = False
        upload_response = session.put(file_upload_url, data=upload_file_data)
        upload_status_code = upload_response.status_code
        if upload_status_code != 200:
            logger.error(f"上传文件失败,返回状态码为:{upload_response.status_code},请检查minerU配置!")
            raise RuntimeError(f"上传文件失败,返回状态码为:{upload_response.status_code},请检查minerU配置!")

    logger.info(f">>>向{file_upload_url}上传{pdf_path_obj}成功>>>")

    # -------轮询获取解析结果-------
    # 设置最大超时时间(单位：s)
    timeout = 600

    # 设置轮询的间隔时间(单位：s)
    interval_time = 3

    # 设置起始时间
    start_time = time.time()

    while True:
        if time.time() - start_time > timeout:
            logger.error("轮询超时,请检查minerU配置!")
            raise TimeoutError("轮询超时,请检查minerU配置!")

        poll_url = f"{mineru_config.base_url}/extract-results/batch/{batch_id}"

        try:
            poll_response = requests.get(poll_url, headers=header)
        except Exception as e:
            logger.warning("请求出现异常!可以稍后重试!!")
            time.sleep(interval_time)
            continue

        poll_response_status_code = poll_response.status_code
        if poll_response_status_code != 200:
            if 500 <= poll_response_status_code < 600:
                logger.warning(f"可有修复的网络异常,状态码为:{poll_response_status_code}")
                time.sleep(interval_time)
                continue
            else:
                logger.error(f"不可修复的网络状态异常,状态码为:{poll_response_status_code}")
                raise RuntimeError(f"不可修复的网络状态异常,状态码为:{poll_response_status_code}")

        # 获取服务器响应数据
        poll_response_dict = poll_response.json()
        poll_response_dict_code = poll_response_dict.get("code")
        poll_response_dict_msg = poll_response_dict.get("msg")

        if poll_response_dict_code != 0:
            logger.error(f"轮询业务异常,错误码:{poll_response_dict_code},失败信息:{poll_response_dict_msg}")
            raise RuntimeError(f"轮询业务异常,错误码:{poll_response_dict_code},失败信息:{poll_response_dict_msg}")

        extract_result = poll_response_dict.get("data").get("extract_result")[0]
        extract_result_state = extract_result.get("state")
        extract_result_err_msg = extract_result.get("err_msg")
        if extract_result_state == "done":
            zip_url = extract_result.get("full_zip_url")
            if not zip_url:
                logger.error("已经完成了解析,但是zip地址为空!!")
                raise RuntimeError("已经完成了解析,但是zip地址为空!!")
            logger.info(f">>>获取mineru服务器的解析结果：{zip_url}>>>")
            return zip_url
        elif extract_result_state == "failed":
            logger.error(f"已经完成了解析,但是失败了!!失败信息:{extract_result_err_msg}")
            raise RuntimeError(f"已经完成了解析,但是失败了!!失败信息:{extract_result_err_msg}")
        else:
            logger.warning(f"解析正在进行中,状态:{extract_result_state}!")
            time.sleep(interval_time)
            continue

@step_log("download_extract")
def download_extract(zip_url, local_dir_obj, stem):
    # --------下载解析结果--------
    with requests.session() as session:
        session.trust_env = False
        response = session.get(zip_url, timeout=60)

        if response.status_code != 200:
            logger.error(f"从{zip_url}下载文件失败!")
            raise RuntimeError(f"从{zip_url}下载文件失败!")

    zip_path_obj:Path = local_dir_obj / f"{stem}_result.zip"

    zip_path_obj.write_bytes(data=response.content)

    # --------对结果进行解压--------
    #指定解压目录
    extract_path_obj:Path = local_dir_obj / stem

    if extract_path_obj.is_dir():
        shutil.rmtree(extract_path_obj)

    extract_path_obj.mkdir(parents=True, exist_ok=True)

    shutil.unpack_archive(zip_path_obj, extract_path_obj)
    logger.success(f"解压{zip_path_obj}到{extract_path_obj}目录成功")

    # --------对解压结果改名--------
    md_file_list = list(extract_path_obj.rglob("*.md"))

    for md_file_obj in md_file_list:
        if md_file_obj.stem == stem:
            logger.info(f"文件{md_file_obj}解压成功")
            return md_file_obj

    target_path_obj = None
    for md_file_obj in md_file_list:
        if md_file_obj.name == "full.md":
            target_path_obj = md_file_obj

    if not target_path_obj:
        target_path_obj = md_file_list[0]


    final_md_path_obj = target_path_obj.rename(target_path_obj.with_name(f"{stem}.md"))
    logger.info(f"文件{final_md_path_obj}解压成功")
    return final_md_path_obj



@node_log("node_pdf_to_md")
def node_pdf_to_md(state: ImportGraphState) -> ImportGraphState:
    """
    节点: PDF转Markdown (node_pdf_to_md)
    """

    # 1. 添加当前节点到运行中列表
    add_running_task(state.get("task_id"), "node_pdf_to_md")

    # 2. 从状态中读取数据并进行校验
    pdf_path_obj, local_dir_obj = validate_get_data(state)

    # 3. 添加文件到MinerU进行解析
    zip_url = upload_and_poll(pdf_path_obj)

    # 4. 下载解析结果并解压
    md_path = download_extract(zip_url, local_dir_obj, pdf_path_obj.stem)
    
    # 5. 更新状态
    state["md_path"] = md_path

    # 6. 添加当前节点到已完成列表
    add_done_task(state.get("task_id"), "node_pdf_to_md")
    return state


if __name__ == "__main__":
    # 单元测试：验证PDF转MD全流程
    logger.info("===== 开始node_pdf_to_md节点单元测试 =====")

    test_pdf_path = PROJECT_ROOT / "doc" / "hak180产品安全手册.pdf"
    # 构造测试状态
    test_state = create_default_state(
        task_id="test_pdf2md_task_001",
        pdf_path=str(test_pdf_path),
        local_dir=PROJECT_ROOT / "output"
    )

    node_pdf_to_md(test_state)
