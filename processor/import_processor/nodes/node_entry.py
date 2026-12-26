import sys
from pathlib import Path
from common.logging.logger import logger, node_log
from processor.import_processor.state import ImportGraphState, create_default_state
from utils.task_utils import add_running_task, add_done_task


@node_log("node_entry")
def node_entry(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 入口节点 (node_entry)
    """

    # 1. 添加当前节点到运行中列表
    add_running_task(state.get("task_id"), "node_entry")

    # 2.从状态中获取数据并进行校验
    local_file_path = state.get("local_file_path")

    if not local_file_path:
        logger.error("没有从状态中获取local_file_path，流程结束")
        raise RuntimeError("没有从状态中获取local_file_path，流程结束")

    # 3.判断文件类型，并根据文件类型更新参数
    if local_file_path.endswith(".pdf"):
        state["is_pdf_read_enabled"] = True
        state["is_md_read_enabled"] = False
        state["pdf_path"] = local_file_path
        state["md_path"] = None
    elif local_file_path.endswith(".md"):
        state["is_md_read_enabled"] = True
        state["is_pdf_read_enabled"] = False
        state["md_path"] = local_file_path
        state["pdf_path"] = None
    else:
        logger.warning("文件类型不支持")
        add_done_task(state.get("task_id"), "node_entry")
        return state

    # 4.更新file_title
    file_title = Path(local_file_path).stem
    state["file_title"] = file_title

    # 5.添加当前节点到已完成列表
    add_done_task(state.get("task_id"), "node_entry")

    return state


if __name__ == '__main__':
    # 单元测试：覆盖不支持类型、MD、PDF三种场景
    logger.info("===== 开始node_entry节点单元测试 =====")

    # 测试1: 不支持的TXT文件
    # test_state1 = create_default_state(
    #     task_id="test_task_001",
    #     local_file_path="联想海豚用户手册.md"
    # )
    # final_state = node_entry(test_state1)

    # 测试2: MD文件
    test_state2 = create_default_state(
        task_id="test_task_002",
        local_file_path="小米用户手册.pdf"
    )
    final_state = node_entry(test_state2)

    # 测试3: PDF文件
    # test_state3 = create_default_state(
    #     task_id="test_task_003",
    #     local_file_path="万用表的使用.docx"
    # )
    # final_state = node_entry(test_state3)

    logger.info("===== 结束node_entry节点单元测试 =====")
    logger.success(final_state)
