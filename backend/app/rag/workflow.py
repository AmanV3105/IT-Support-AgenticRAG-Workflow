import logging
import sqlite3
from pathlib import Path
from typing import Literal
from backend.app.rag.agentState import RAGState, GradeState, RouteState, HistoryAnswerState
from langchain_tavily import TavilySearch
from backend.app.core.config import get_settings
from langchain_groq import ChatGroq
from backend.app.rag.vectorStore import get_retriever
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

logger = logging.getLogger(__name__)
settings = get_settings()

llm = None
tavily_tool = None

def model():
    global llm
    if llm is None:
        if not settings.groq_api_key:
            raise RuntimeError("GROQ API KEY MISSING")
        llm = ChatGroq(model=settings.groq_model, api_key=settings.groq_api_key)
    return llm

def router_llm(state: RAGState):
    """Classify the following Question as Generic or to be found in knowledge Base"""
    question = state["user_query"]
    history = conversation_context(state)
    res = model().with_structured_output(RouteState, method="json_mode").invoke(f"""
You are a router for an Agentic RAG assistant.

Route to "kb" for questions that may be answered from the private knowledge
base, including questions about uploaded documents, company or product
information, procedures, policies, technical topics, and factual details.

Route to "direct" only for greetings, thanks, acknowledgements, or very
simple conversation that does not require factual knowledge. Also route to
"direct" when the question depends on this conversation's history, such as
asking the user's name, what they previously said, or referring to an earlier
answer. Use "direct" for generic questions that are not specifically about
the private knowledge base; the direct node checks history first and uses web
search only when history cannot answer.

When uncertain, choose "kb" so the private knowledge base is checked first.

Conversation history:
{history}

Question:
{question}

Return your response as valid JSON.
Example:
{{"route": "kb"}}
""")
    return {"current_query": question, "source_used": res.route}


def retrieve_kb(state: RAGState):
    question = state["current_query"]
    thread_namespace = f"{settings.namespace}:thread:{state['thread_id']}"
    results = get_retriever(thread_namespace).invoke(question)
    results += get_retriever(settings.namespace).invoke(question)
    return {"kb_docs": results, "source_used": "kb"}


def conversation_context(state: RAGState) -> str:
    """Format recent messages so answer nodes can use the current thread."""
    messages = state.get("messages", [])[-10:]
    return "\n".join(
        f"{'User' if isinstance(message, HumanMessage) else 'Assistant'}: {message.content}"
        for message in messages
        if message.content
    )


def direct_ans(state: RAGState):
    question = state["current_query"]
    history = conversation_context(state)
    history_result = model().with_structured_output(
        HistoryAnswerState, method="json_mode"
    ).invoke(f"""
You answer questions using the conversation history below.

Set found=true only when the history contains enough information to answer
the question. For greetings and simple conversation, set found=true and
provide a natural response. If the answer is not in history, set found=false
and leave answer empty. Do not guess.

Return only valid JSON in this shape:
{{"found": true, "answer": "..."}}

Conversation history:
{history}

Latest question:
{question}
""")

    if history_result.found:
        res = history_result.answer
    else:
        thread_namespace = f"{settings.namespace}:thread:{state['thread_id']}"
        thread_docs = get_retriever(thread_namespace).invoke(question)
        thread_context = "\n\n".join(doc.page_content for doc in thread_docs)
        kb_result = model().with_structured_output(
            HistoryAnswerState, method="json_mode"
        ).invoke(f"""
Answer the question only from the uploaded-document context below.
Set found=true only when the context contains the answer. Otherwise set
found=false and leave answer empty. Do not guess.

Return only valid JSON in this shape:
{{"found": true, "answer": "..."}}

Question:
{question}

Uploaded-document context:
{thread_context}
""")

        if kb_result.found:
            res = kb_result.answer
        elif settings.tavily_api_key:
            web_result = web_search().invoke(question)
            res = model().invoke(f"""
Answer the question using only this Tavily web-search result.
If the result is insufficient, say so clearly.

Question:
{question}

Web-search result:
{web_result}
""").content
        else:
            res = (
                "I could not find the answer in this conversation, uploaded "
                "documents, or web search."
            )

    return {"answer": res, "source_used": "direct", "messages": [AIMessage(content=res)]}


def grade_kb_evidence(state: RAGState):
    question = state["current_query"]
    context = "\n\n".join(
        f"Source: {doc.metadata.get('source')}\n{doc.page_content}"
        for doc in state["kb_docs"]
    )
    res = model().with_structured_output(GradeState, method="json_mode").invoke(f"""You are an evidence grader.

Question:
{question}

Private KB evidence:
{context}
ß
Can this private KB evidence answer the question?
Return "Good" if it can answer.
Return "Weak" if it cannot answer or is incomplete.

Return your response as valid JSON.
Example:
{{"grade": "Good"}}""")
    return {"kb_grade": res.grade}


def generate_from_kb(state: RAGState):
    question = state["current_query"]

    context = "\n\n".join(
        f"[KB Source: {doc.metadata.get('source')}]\n{doc.page_content}"
        for doc in state["kb_docs"]
    )

    answer = model().invoke(f"""
You are a technical instructor.

Answer using ONLY the private KB context.

Rules:
- Beginner-friendly explanation.
- Do not invent unsupported details.
- Mention that the answer is based on the private KB.
- Include source type: Private KB.

Question:
{question}

Private KB context:
{context}
""").content

    return {"answer": answer, "messages": [AIMessage(content=answer)]}


def web_search():
    global tavily_tool
    if tavily_tool is None:
        if not settings.tavily_api_key:
            raise RuntimeError("TAVILY API KEY MISSING")
        tavily_tool = TavilySearch(
            max_results=1, topic="general", include_answer=True, include_raw_content=False, tavily_api_key = settings.tavily_api_key
        )
    return tavily_tool

def search_web(state: RAGState):
    search = web_search()
    question = state["current_query"]
    res = search.invoke(question)
    return {"web_result": res}


def grade_web_evidence(state: RAGState):
    question = state["current_query"]
    web_res = state["web_result"]
    res = model().with_structured_output(GradeState, method="json_mode").invoke(f"""
        This is the Question: {question}\n
        This is the result from web search: {web_res}\n
        Can this web evidence answer the question?
Return "Good" if it can answer.
Return "Weak" if it cannot answer or is incomplete.

Return your response as valid JSON.
Example:
{{"grade": "Good"}}
""")
    return {'web_grade' : res.grade}

def generate_from_web(state : RAGState):
    question = state['current_query']
    web_res = state['web_result']
    res = model().invoke(f'''
You are a technical instructor.

The private KB was insufficient, so web search was used.

Answer using ONLY the web search context.

Rules:
- Beginner-friendly explanation.
- Do not invent unsupported details.
- Mention that the answer is based on Tavily web search.
- Include source type: Web Search.
- If URLs are present in context, include the most useful URLs.

Question:
{question}

Web search context:
{web_res}
''').content
    return {'answer' : res, 'messages': [AIMessage(content=res)]}

def rewrite_query(state : RAGState):
    question = state["user_query"]
    retry_count = state["retry_count"] + 1

    rewritten_res = model().invoke(f'''
Rewrite the question for better retrieval and web search.

Rules:
- Preserve original intent.
- Make it specific and search-friendly.
- Do not answer.
- Return only the rewritten query.

Original question:
{question}
''').content
    return {'current_query' : rewritten_res, 'retry_count' : retry_count}

def answer_insufficient(state : RAGState):
    res = """
        "I could not find enough reliable evidence in the private knowledge base "
        "or the web search results to answer this confidently. "
        "Please provide more specific documents or rephrase the question."
        """

    return {"answer": res, "messages": [AIMessage(content=res)]}


def prepare_query(state: RAGState, config: RunnableConfig):
    """Translate a new chat message into the fields used by the RAG graph."""
    messages = state.get("messages", [])
    question = next(
        (message.content for message in reversed(messages) if isinstance(message, HumanMessage)),
        state.get("user_query", ""),
    )
    thread_id = config.get("configurable", {}).get("thread_id", "default")
    return {
        "thread_id": str(thread_id),
        "user_query": question,
        "current_query": question,
        "retry_count": 0,
    }

def route_kb_direct(state : RAGState) -> Literal["retrieve_kb", "direct_ans"]:
    if (state['source_used'] == 'kb'):
        return 'retrieve_kb'
    else:
        return 'direct_ans'

def good_weak_route(state : RAGState) -> Literal['generate_from_kb', 'search_web', 'answer_insufficient']:
    if(state['kb_grade'] == 'Good'):
        return 'generate_from_kb'
    if not settings.tavily_api_key:
        return 'answer_insufficient'
    return 'search_web'

MAX_RETRIES = max(1, settings.max_retries)
def route_web(state : RAGState) -> Literal['generate_from_web', 'answer_insufficient', 'rewrite_query']:
    if(state['web_grade'] == 'Good'):
        return 'generate_from_web'
    else:
        if(state['retry_count'] > MAX_RETRIES):
            return 'answer_insufficient'
        return 'rewrite_query'
    
def build_graph():
    graph = StateGraph(RAGState)
    graph.add_node("prepare_query", prepare_query)
    graph.add_node("router_llm", router_llm)
    graph.add_node("retrieve_kb", retrieve_kb)
    graph.add_node("direct_ans", direct_ans)
    graph.add_node("grade_kb_evidence", grade_kb_evidence)
    graph.add_node("generate_from_kb", generate_from_kb)
    graph.add_node("search_web", search_web)
    graph.add_node("grade_web_evidence", grade_web_evidence)
    graph.add_node("generate_from_web", generate_from_web)
    graph.add_node("rewrite_query", rewrite_query)
    graph.add_node('answer_insufficient', answer_insufficient)

    graph.add_edge(START, 'prepare_query')
    graph.add_edge('prepare_query', 'router_llm')
    graph.add_conditional_edges('router_llm', route_kb_direct)
    graph.add_edge('retrieve_kb', 'grade_kb_evidence')
    graph.add_edge('direct_ans', END)
    graph.add_conditional_edges('grade_kb_evidence', good_weak_route)
    graph.add_edge('search_web', 'grade_web_evidence')
    graph.add_edge('generate_from_kb', END)
    graph.add_conditional_edges('grade_web_evidence', route_web)
    graph.add_edge('rewrite_query', 'retrieve_kb')
    graph.add_edge('generate_from_web', END)
    graph.add_edge('answer_insufficient', END)

    db_path = Path(settings.audit_db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    checkpointer = SqliteSaver(conn=conn)
    checkpointer.setup()
    return graph.compile(checkpointer=checkpointer)


chatbot = build_graph()


def get_all_threads():
    return list({
        checkpoint.config["configurable"]["thread_id"]
        for checkpoint in chatbot.checkpointer.list(None)
        if checkpoint.config.get("configurable", {}).get("thread_id")
    })


def ask(question: str, thread_id: str = "default"):
    result = chatbot.invoke(
        {"messages": [HumanMessage(content=question)]},
        config={"configurable": {"thread_id": str(thread_id)}},
    )
    return result["answer"]

