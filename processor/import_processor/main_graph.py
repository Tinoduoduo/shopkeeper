from langgraph.constants import START, END
from langgraph.graph import StateGraph
from common.logging.logger import logger
from processor.import_processor.nodes.node_bge_embedding import node_bge_embedding
from processor.import_processor.nodes.node_document_split import node_document_split
from processor.import_processor.nodes.node_entry import node_entry
from processor.import_processor.nodes.node_import_milvus import node_import_milvus
from processor.import_processor.nodes.node_item_name_recognition import node_item_name_recognition
from processor.import_processor.nodes.node_md_img import node_md_img
from processor.import_processor.nodes.node_pdf_to_md import node_pdf_to_md
from processor.import_processor.state import ImportGraphState, create_default_state

#定义状态机
builder = StateGraph(state_schema=ImportGraphState)

#添加节点
builder.add_node("node_entry", node_entry)
builder.add_node("node_pdf_to_md", node_pdf_to_md)
builder.add_node("node_md_img", node_md_img)
builder.add_node("node_document_split", node_document_split)
builder.add_node("node_item_name_recognition", node_item_name_recognition)
builder.add_node("node_bge_embedding", node_bge_embedding)
builder.add_node("node_import_milvus", node_import_milvus)

#添加普通边
builder.add_edge(START, "node_entry")

#定义路由函数
def after_node_entry(state: ImportGraphState):
    if state.get("is_md_read_enabled"):
        return "node_md_img"
    elif state.get("is_pdf_read_enabled"):
        return "node_pdf_to_md"
    else:
        return END

#添加条件边
builder.add_conditional_edges(
    "node_entry",
    after_node_entry,
    path_map={
        "node_md_img":"node_md_img",
        "node_pdf_to_md":"node_pdf_to_md",
        END:END
    }
)

#添加普通边
builder.add_edge("node_pdf_to_md","node_md_img")
builder.add_edge("node_md_img","node_document_split")
builder.add_edge("node_document_split","node_item_name_recognition")
builder.add_edge("node_item_name_recognition","node_bge_embedding")
builder.add_edge("node_bge_embedding","node_import_milvus")
builder.add_edge("node_import_milvus",END)

#图编译
kb_import_app = builder.compile()

if __name__ == '__main__':
    if __name__ == "__main__":
        logger.info("===== 开始测试 =====")

        initial_state = create_default_state(local_file_path="万用表RS-12的使用.pdf")
        final_state = None
        kb_import_app.invoke(initial_state)
        logger.info("图结构:")
        # uv add grandalf
        kb_import_app.get_graph().print_ascii()

        logger.info("===== 测试结束 =====")