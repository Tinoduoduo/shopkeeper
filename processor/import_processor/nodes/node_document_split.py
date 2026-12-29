import json
import re
from pathlib import Path
import os
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter
from sympy.codegen.ast import none

from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState
from utils.task_utils import add_running_task, add_done_task

# 文本切块最大长度
CHUNK_MAX_SIZE = 1000

# 文本切块基准长度
CHUNK_SIZE = 600

# 文本重叠长度
CHUNK_OVERLAP = 50

# 最小碎片阈值
CHUNK_MIN_SIZE = 400


@step_log("validate_get_date")
def validate_get_date(state):
    # 从状态中获取md_content
    md_content = state.get("md_content")
    # 从状态中获取md_path
    md_path = state.get("md_path")
    # 从状态中获取file_title
    file_title = state.get("file_title")

    if not md_content:
        if (not md_path) or (not Path(md_path).is_file()):
            logger.error("md_content内容为空,md_path也为空或者没有对应的文件,业务无法继续,提前终止!")
            raise ValueError("md_content内容为空,md_path也为空或者没有对应的文件,业务无法继续,提前终止!")

        md_content = Path(md_path).read_text(encoding="utf-8")
        state["md_content"] = md_content

    if not file_title:
        file_title = Path(md_path).stem
        logger.warning(f"file_title为空,给与默认值:{file_title}")
        state['file_title'] = file_title

    # 处理不同系统的换行符
    md_content = md_content.replace("\r\n", "\n").replace("\r", "\n")

    return md_content, md_path, file_title


@step_log("document_split_by_title")
def document_split_by_title(md_content, file_tile):
    # 定义一个列表用于接收返回的数据
    chunks = list()

    # 当前激活的标题
    current_title = None

    # 存储正文数据的缓冲区
    current_content_lines = []

    # 存储孤儿数据的缓冲区
    orphan_content = []

    # 判断是不是代码块的标记位
    is_code = False

    # 存储标题的标题栈
    heading_stack = []

    # 用于匹配标题的正则表达式
    title_rep = re.compile(r"^#{1,6}\s.+")

    # 使用\n对文档进行切分
    document_list = md_content.splitlines()

    # 对md_content遍历每行的数据
    for line in document_list:
        line_strip = line.strip()
        if not line_strip:
            continue

        # 判断是不是代码块
        if line_strip.startswith("```") or line_strip.startswith("~~~"):
            is_code = not is_code
            if not current_title:
                orphan_content.append(line_strip)
            else:
                current_content_lines.append(line_strip)
            continue

        # 判断是不是代码块
        if is_code:
            if not current_title:
                orphan_content.append(line)
            else:
                current_content_lines.append(line)
            continue

        # 判断当前行是不是标题行
        if title_rep.match(line_strip):
            # ---处理标题---
            # 对激活的标题进行结算
            if current_title and len(current_content_lines) > 0:
                # 判断是否是孤儿数据
                if len(orphan_content) > 0:
                    current_content_lines = orphan_content + current_content_lines
                    orphan_content = []

                full_content = current_title + "\n" + "\n".join(current_content_lines)

                chunks.append({
                    "file_title": file_tile,
                    "title": current_title,
                    "content": full_content
                })
                current_content_lines = []

            # 维护标题栈以及当前激活标题
            # 获取当前行的标题层级
            heading_level = len(line_strip) - len(line_strip.lstrip("#"))

            # 处理跳级
            while len(heading_stack) < heading_level:
                heading_stack.append(None)

            # 处理缩级
            heading_stack = heading_stack[:heading_level]

            # 更新对应标题层级的标题名
            heading_stack[heading_level - 1] = line_strip

            # 拼接激活的标题名
            current_title = "\n".join([h for h in heading_stack if h])
            continue

        else:
            # ---处理正文---
            if not current_title:
                orphan_content.append(line_strip)
            else:
                current_content_lines.append(line_strip)

    # 最后标题的结算处理
    if current_title and (len(current_content_lines) > 0 or len(orphan_content) > 0):
        if len(orphan_content) > 0:
            current_content_lines = orphan_content + current_content_lines
            orphan_content = []

        full_content = current_title + "\n" + "\n".join(current_content_lines)
        chunks.append({
            "file_title": file_tile,
            "title": current_title,
            "content": full_content
        })
    elif not current_title and len(orphan_content) > 0:
        chunks.append({
            "file_title": file_tile,
            "title": file_tile,
            "content": "\n".join(orphan_content)
        })

    logger.info(f"已经根据标题进行多级切块（极简稳健版），现有的块: {len(chunks)}")
    return chunks


@step_log("_split_chunk_content")
def _split_chunk_content(chunk):
    # 定义一个列表用于接收返回的数据
    sub_chunk = []

    content = chunk.get("content")
    prefix = chunk.get("title") + "\n"
    deal_content = content[len(prefix):]

    # 创建递归切分器对象
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE - len(prefix),  # 需要去除前缀的长度
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " "]
    )

    # 对切分后的列表进行遍历
    for index, text in enumerate(splitter.split_text(deal_content), start=1):
        sub_chunk.append({
            "file_title": chunk.get("file_title"),
            "parent_title": chunk.get("title"),
            "title": f"{chunk.get("title")}_{index}",
            "part": index,
            "content": prefix + text
        })

    return sub_chunk


@step_log("_merge_chunk_content")
def _merge_chunk_content(refined_chunks):
    # 定义一个列表用于接收返回的数据
    merged_chunks = list()

    base_chunk = None

    # 遍历切分后的chunk列表
    for next_chunk in refined_chunks:
        if base_chunk is None:
            base_chunk = next_chunk
            continue

        is_too_short = len(base_chunk.get("content")) <= CHUNK_MIN_SIZE
        # 先判断长度
        if is_too_short:
            # 继续判断是不是同一parent_title
            is_same_parent_title = base_chunk.get("parent_title") and (
                    base_chunk.get("parent_title") == next_chunk.get("parent_title"))
            if is_same_parent_title:
                # 最后判断加在一起的长度是否大于CHUNK_MAX_SIZE
                base_content = base_chunk.get("content")
                next_clear_content = next_chunk.get("content")[len(next_chunk.get("parent_title")) + 1:]
                is_merged_too_long = len(base_content) + len(next_clear_content) > CHUNK_MIN_SIZE
                if not is_merged_too_long:
                    base_chunk['content'] = base_content + "\n" + next_clear_content
                else:
                    merged_chunks.append(base_chunk)
                    base_chunk = next_chunk
            else:
                merged_chunks.append(base_chunk)
                base_chunk = next_chunk
        else:
            merged_chunks.append(base_chunk)
            base_chunk = next_chunk

    if base_chunk:
        merged_chunks.append(base_chunk)
    logger.info(f"完成小于400的chunk的合并,合并后的数量:{len(merged_chunks)}")

    return merged_chunks


@step_log("refine_split_and_merge_chunks")
def refine_split_and_merge_chunks(chunks) -> list[dict[str, Any]]:
    # 定义一个列表用于接收返回的数据
    refined_chunks = list()

    # 对按照标题切分后的列表进行遍历
    for chunk in chunks:
        if len(chunk["content"]) > CHUNK_SIZE:
            refined_chunks.extend(_split_chunk_content(chunk))
        else:
            refined_chunks.append(chunk)

    logger.info(f"chunks经过超长以后向短切割处理! 切割后的数量:{len(refined_chunks)}")

    refined_chunks = _merge_chunk_content(refined_chunks)
    return refined_chunks


@step_log("padding_chunks_metadata")
def padding_chunks_metadata(chunks):
    for chunk in chunks:
        if "parent_title" not in chunk:
            chunk["parent_title"] = chunk.get("title")

        if "part" not in chunk:
            chunk["part"] = 1

    logger.info(f"完成chunks的元素补充,所有属性都完整!")


@step_log("backup_chunks_json")
def backup_chunks_json(chunks, md_path):
    md_path_obj = Path(md_path)
    split_chunks_path_obj = md_path_obj.with_name(md_path_obj.stem + ".json")

    split_chunks_path_obj.write_text(json.dumps(chunks, indent=4, ensure_ascii=False), encoding="utf-8")
    logger.info(f"完成chunks数据的备份,备份位置:{str(split_chunks_path_obj)}")

@node_log("node_document_split")
def node_document_split(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 文档切分 (node_document_split)
    """
    # 1.添加当前节点到运行时列表
    add_running_task(task_id=state.get("task_id"), node_name="node_document_split")

    # 2.从状态中加载数据并校验
    md_content, md_path, file_tile = validate_get_date(state)

    # 3.按照标题进行切分 --保语义
    chunks = document_split_by_title(md_content, file_tile)

    # 4.精细化切分 --(第一步：切 保长度 chunk_overlap --边界处理 第二步：贪心合并)
    chunks = refine_split_and_merge_chunks(chunks)

    # 5.补充元数据信息
    padding_chunks_metadata(chunks)

    # 6.将chunks持久化到硬盘上
    backup_chunks_json(chunks, md_path)

    # 7.更新状态
    state["chunks"] = chunks

    # 8.添加当前节点到已完成列表
    add_done_task(task_id=state.get("task_id"), node_name="node_document_split")

    return state


if __name__ == '__main__':
    # 测试MD文件路径（需手动将测试文件放入对应目录）
    test_md_path = r"D:\myapps\JetBrains\Shopkeeper_Brain\output\hak180产品安全手册\hak180产品安全手册_new.md"

    test_state = {
        "md_path": test_md_path,
        "task_id": "test_task_123456"
    }

    result_state = node_document_split(test_state)
