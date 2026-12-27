import logging
from typing import Literal
from backend.app.rag.agentState import RAGState, GradeState, RouteState
from langchain_tavily import TavilySearch
from backend.app.core.config import get_settings
from langchain_groq import ChatGroq
from backend.app.rag.vectorStore import get_retriever
from langgraph.graph import StateGraph, START, END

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

router_model = model.with_structured_output(RouteState, method="json_mode")


def router_llm(state: RAGState):
    """Classify the following Question as Generic or to be found in knowledge Base"""
    question = state["user_query"]
    res = router_model.invoke(f"""
You are a router for an Agentic RAG assistant.

Route to "kb" if the user asks about:
- Agentic RAG
- LangGraph Agentic RAG workflow
- retrieval grading
- query rewriting
- RAG architecture
- retriever tools
- web fallback in RAG

Route to "direct" only for greetings, thanks, or very simple conversation.

Question:
{question}

Return your response as valid JSON.
Example:
{{"route": "kb"}}
""")
    return {"current_query": question, "source_used": res.route}


def retrieve_kb(state: RAGState):
    question = state["current_query"]
    res = get_retriever().invoke(question)
    return {"kb_docs": res, "source_used": "kb"}


def direct_ans(state: RAGState):
    question = state["current_query"]
    res = model.invoke(question).content
    return {"answer": res, "source_used": "direct"}


grade_model = model.with_structured_output(GradeState, method="json_mode")


def grade_kb_evidence(state: RAGState):
    question = state["current_query"]
    context = "\n\n".join(
        f"Source: {doc.metadata.get('source')}\n{doc.page_content}"
        for doc in state["kb_docs"]
    )
    res = grade_model.invoke(f"""You are an evidence grader.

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

    answer = model.invoke(f"""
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

    return {"answer": answer}


def web_search():
    global tavily_tool
    if tavily_tool is None:
        if not settings.tavily_api_key:
            raise RuntimeError("TAVILY API KEY MISSING")
        tavily_tool = TavilySearch(
            max_results=1, topic="general", include_answer=True, include_raw_content=False
        )

def search_web(state: RAGState):
    search = web_search()
    question = state["current_query"]
    res = search.invoke(question)
    return {"web_result": res}


def grade_web_evidence(state: RAGState):
    question = state["current_query"]
    web_res = state["web_result"]
    res = grade_model.invoke(f"""
        This is the Question : {web_res} \n , and this is the result from web search {web_res} \n, Can this web evidence answer the question?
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
    res = model.invoke(f'''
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
    return {'answer' : res}

def rewrite_query(state : RAGState):
    question = state["user_query"]
    retry_count = state["retry_count"] + 1

    rewritten_res = model.invoke(f'''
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

    return {
        "answer": res
    }

def route_kb_direct(state : RAGState) -> Literal["retrieve_kb", "direct_ans"]:
    if (state['source_used'] == 'kb'):
        return 'retrieve_kb'
    else:
        return 'direct_ans'

def good_weak_route(state : RAGState) -> Literal['generate_from_kb', 'search_web']:
    if(state['kb_grade'] == 'Good'):
        return 'generate_from_kb'
    return 'search_web'

MAX_RETRIES = settings.max_retries | 1
def route_web(state : RAGState) -> Literal['generate_from_web', 'answer_insufficient', 'rewrite_query']:
    if(state['web_grade'] == 'Good'):
        return 'generate_from_web'
    else:
        if(state['retry_count'] > MAX_RETRIES):
            return 'answer_insufficient'
        return 'rewrite_query'
    
def build_graph():
    graph = StateGraph(RAGState)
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

    graph.add_edge(START, 'router_llm')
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

    return graph.compile()

def ask(question : str):
    return build_graph().invoke({'user_query' : question, 'current_query': question, 'retry_count' : 0})

