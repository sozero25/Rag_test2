import streamlit as st
import tiktoken
import tempfile
import os

from loguru import logger

from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.prompts import MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders import Docx2txtLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langserve import RemoteRunnable


# 원격 LLM 도메인 설정
REMOTE_URL = "https://variety-wireless-striving.ngrok-free.dev/llm/"


# 토큰 길이 계산
def tiktoken_len(text):
    tokenizer = tiktoken.get_encoding("cl100k_base")
    tokens = tokenizer.encode(text)
    return len(tokens)


# 업로드된 문서에서 텍스트 추출
def get_text(docs):
    doc_list = []

    for doc in docs:
        suffix = os.path.splitext(doc.name)[1].lower()

        with tempfile.NamedTemporaryFile(
            delete=False, suffix=suffix
        ) as file:
            file.write(doc.getvalue())
            file_name = file.name

        try:
            logger.info(f"Uploaded: {doc.name}")

            if suffix == ".pdf":
                loader = PyPDFLoader(file_name)

            elif suffix == ".docx":
                loader = Docx2txtLoader(file_name)

            else:
                continue

            documents = loader.load()
            doc_list.extend(documents)

        finally:
            os.remove(file_name)

    return doc_list


# 텍스트를 Chunk 단위로 분할
def get_text_chunk(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        length_function=tiktoken_len
    )

    chunks = text_splitter.split_documents(text)
    return chunks


# 임베딩 모델 생성
@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="jhgan/ko-sroberta-multitask",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


# 벡터 저장소 생성
def get_vectorstore(text_chunks):
    embeddings = get_embeddings()

    vectordb = FAISS.from_documents(
        text_chunks,
        embeddings
    )

    return vectordb


# 검색된 문서 내용 결합
def format_docs(docs):
    return "\n\n".join(
        doc.page_content for doc in docs
    )


def main():

    st.set_page_config(
        page_title="Streamlit_remote_RAG",
        page_icon="📚"
    )

    st.markdown(
    """
    <h1 style="font-style: italic; font-weight: bold;">
        RAG_test4 <span style="color: #FF2020;">Q/A Chat</span> 📚
    </h1>
    """,
    unsafe_allow_html=True
)


    # 세션 상태 초기화
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "processComplete" not in st.session_state:
        st.session_state.processComplete = False

    if "retriever" not in st.session_state:
        st.session_state.retriever = None


    # 대화 기록 출력
    def print_history():
        for msg in st.session_state.messages:

            if isinstance(msg, HumanMessage):
                role = "user"
            else:
                role = "assistant"

            st.chat_message(role).write(msg.content)


    # 대화 기록 추가
    def add_history(role, content):

        if role == "user":
            message = HumanMessage(content=content)

        else:
            message = AIMessage(content=content)

        st.session_state.messages.append(message)


    # 사이드바
    with st.sidebar:

        st.header("Document Upload")

        uploaded_files = st.file_uploader(
            "Upload your files",
            type=["pdf", "docx"],
            accept_multiple_files=True
        )

        process = st.button("Process")

        if process:

            if not uploaded_files:
                st.warning("파일을 업로드해 주세요.")

            else:

                # 이전 문서 검색 상태 초기화
                st.session_state.retriever = None
                st.session_state.processComplete = False

                try:

                    with st.spinner("문서 처리 중..."):

                        files_text = get_text(uploaded_files)

                        text_chunks = get_text_chunk(
                            files_text
                        )

                        if not text_chunks:
                            st.error("추출된 텍스트가 없습니다.")

                        else:

                            vectorstore = get_vectorstore(
                                text_chunks
                            )

                            retriever = vectorstore.as_retriever(
                                search_type="mmr",
                                search_kwargs={"k": 2}
                            )

                            st.session_state.retriever = retriever

                            st.session_state.processComplete = True

                            st.success("문서 처리 완료!")


                            # 추가: 문서 처리 결과 확인
                            st.caption(
                                f"생성된 Chunk 수: {len(text_chunks)}"
                            )

                except Exception as e:
                    st.error(str(e))


        # 현재 챗봇 모드 표시
        if st.session_state.processComplete:
            st.success("RAG Mode")

        else:
            st.info("General Chat Mode")


        # 대화 기록 초기화
        if st.button("Clear Chat"):
            st.session_state.messages = []
            st.rerun()


        # RAG 초기화
        if st.button("Reset RAG"):
            st.session_state.retriever = None
            st.session_state.processComplete = False
            st.rerun()


    # 이전 대화 기록 출력
    print_history()


    # 사용자 질문 입력
    user_input = st.chat_input(
        "메시지를 입력해 주세요."
    )


    if user_input:

        # 이전 대화 기록 보존
        history = st.session_state.messages.copy()

        # 사용자 질문 저장
        add_history("user", user_input)

        # 사용자 질문 출력
        st.chat_message("user").write(user_input)


        with st.chat_message("assistant"):

            # ngrok 도메인을 통한 원격 LLM 호출
            llm = RemoteRunnable(
                REMOTE_URL,
                headers={
                    "ngrok-skip-browser-warning": "true"
                },
                timeout=120
            )


            try:

                # RAG 모드
                if st.session_state.processComplete:

                    retriever = st.session_state.retriever

                    docs = retriever.invoke(user_input)

                    context = format_docs(docs)


                  


                    # 검색 결과가 없는 경우
                    if not context.strip():
                        raise ValueError(
                            "검색된 참고 문서가 없습니다."
                        )


                    # 수정: 참고 문서를 human 메시지에 포함
                    prompt = ChatPromptTemplate.from_messages(
                        [
                            MessagesPlaceholder(
                                variable_name="history"
                            ),

                            (
                                "human",
                                "아래 참고 문서의 내용을 바탕으로 "
                                "질문에 답변하세요.\n"
                                "반드시 참고 문서에 있는 정보를 "
                                "사용하세요.\n"
                                "문서에 없는 내용은 지어내지 말고 "
                                "모른다고 답변하세요.\n\n"
                                "참고 문서:\n{context}\n\n"
                                "질문: {question}"
                            )
                        ]
                    )

                    chain = (
                        prompt
                        | llm
                        | StrOutputParser()
                    )

                    answer = chain.stream(
                        {
                            "context": context,
                            "history": history,
                            "question": user_input
                        }
                    )


                # 일반 대화 모드
                # 기존 성공한 코드 그대로 유지
                else:

                    prompt2 = ChatPromptTemplate.from_messages(
                        [
                            (
                                "system",
                                "질문에 정확하고 간결하게 답변해 주세요."
                            ),

                            MessagesPlaceholder(
                                variable_name="history"
                            ),

                            ("human", "{question}")
                        ]
                    )

                    chain = (
                        prompt2
                        | llm
                        | StrOutputParser()
                    )

                    answer = chain.stream(
                        {
                            "history": history,
                            "question": user_input
                        }
                    )


                # 스트리밍 답변 출력
                response = st.write_stream(answer)

                # AI 답변을 대화 기록에 저장
                add_history("assistant", response)


            except Exception as e:

                # 실패한 질문을 대화 기록에서 제거
                st.session_state.messages.pop()

                st.error(f"LLM 연결 오류: {e}")


if __name__ == "__main__":
    main()
