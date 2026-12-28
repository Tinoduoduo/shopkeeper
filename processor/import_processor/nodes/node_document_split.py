from pathlib import Path

from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState
from utils.task_utils import add_running_task, add_done_task

@step_log("validate_get_date")
def validate_get_date(state):
    # 从状态中获取md_content
    md_content = state.get("md_content")
    # 从状态中获取md_path
    md_path = state.get("md_path")
    # 从状态中获取file_title
    file_title = state.get("file_title")

    if not md_content:
        if (not md_path) or (Path(md_path).is_file()):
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
    # 4.精细化切分 --(第一步：切 保长度 chunk_overlap --边界处理 第二步：贪心合并)
    # 5.补充元数据信息
    # 6.将chunks持久化到硬盘上
    # 7.更新状态
    # state["chunks"] = chunks
    # 8.添加当前节点到已完成列表
    add_done_task(task_id=state.get("task_id"), node_name="node_document_split")

    return state