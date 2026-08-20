from dotenv import load_dotenv
import os 
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI,OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.runnables import RunnableLambda,RunnableParallel,RunnablePassthrough
from langchain_core.prompts import PromptTemplate
from typing import TypedDict
from pydantic import BaseModel
from langchain_core.output_parsers import PydanticOutputParser

load_dotenv()

os.environ['OPENAI_API_KEY'] = os.getenv('API_KEY')

class Answer(TypedDict):
    text:str
    context:str

class Transformer(BaseModel):
    question:str
    answers:list[Answer]

parser1 = PydanticOutputParser(pydantic_object=Transformer)

llm = ChatOpenAI()

url = 'docs/doc.pdf'

loader = PyPDFLoader(url)

docs = loader.load()

#print(len(docs))

#print(docs[0])

splitter = RecursiveCharacterTextSplitter(chunk_size=3000,chunk_overlap=600)

chunks = splitter.split_documents(documents=docs)

embeddings = OpenAIEmbeddings()

vs = FAISS.from_documents(embedding=embeddings,documents=chunks)

retriever = vs.as_retriever(seach_kwargs={'k':5})

def join(docs):
    return{
        'context':'\n\n'.join(d.page_content for d in docs)
    }
q_chain = RunnableParallel({
    'question':RunnablePassthrough(),
    'context':retriever | RunnableLambda(join)
})

'''res = q_chain.invoke('What is the mechanism of transformer?')

print(res)
'''

template1 = '''
 You are an AI research assistant helping users understand academic papers.

Use ONLY the information provided in the context below to answer the question.

Guidelines:
- Stay faithful to the original paper’s terminology and intent.
- If the paper defines a term, prefer that definition.
- If multiple sections support the answer, synthesize them clearly.
- If the context is insufficient, explicitly state that the paper does not provide enough information.

Context:
{context}

Question:
{question}

Answer (clear, concise, and well-structured):
When answering:
- follow the following schema : {format_instructions}
- Do not invent section numbers.
- Keep answers concise but precise.


 
'''

prompt = PromptTemplate(template=template1,input_variables=['question','context'],partial_variables={'format_instructions':parser1.get_format_instructions()})

chain = q_chain | prompt | llm | parser1

q = input('Please enter your query : \n\n')

response = chain.invoke(q)

print(response.answers[0]['text'])
