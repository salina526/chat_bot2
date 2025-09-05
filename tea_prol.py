import sys
import os

# 强制标准输出/错误流使用 UTF-8 编码
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

# 设置环境变量（部分库会读取此变量）
os.environ["PYTHONIOENCODING"] = "utf-8"
# 导入streamlit，并命名为st
import streamlit as st
# 从langchain的chains中导入ConversationChain
from langchain.chains import ConversationChain
# 从langchain_openai中导入ChatOpenAI类
from langchain_openai import ChatOpenAI
# 从langchain.memory中导入ConversationBufferMemory
from langchain.memory import ConversationBufferMemory
# 从langchain.prompts中导入ChatPromptTemplate和MessagesPlaceholder
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder

# 设置网页标题
st.title("学习助手")

test_text = "你好，这是测试内容"
# 尝试输出
st.write(test_text)
# 在侧边栏中添加选择框
with st.sidebar:
    # 第一个下拉框选择学科领域
    subject = st.selectbox("选择学科领域", options=["文学", "数学","金融类","计算机","电子信息类","仪器类","智能感知","交通运输类","能源动力类","核工程类","化工类","航天类","兵器类","食品类"])
    # 第二个下拉框选择讲解风格
    style = st.selectbox("讲解风格", options=["生动形象", "深度解读"])
st.chat_message("assistant").write("我是你的学习助手！")
# 获取提示词模板的函数,接收学科领域和讲解风格作为参数,返回一个提示词模板
def get_prompt_template(subject, style):
    # 定义一个字典，将讲解风格映射到具体的描述
    style_dict = {
        "生动形象": "结合平时的日常生活常见到的场景，举一些生活中的例子来进行对学科的解读。保持回答清晰、简洁，生动形象，目标是为用户快速的更轻而易举的理解该学科是做什么。并给出该学科的发展前景",
        "深度解读": "第一，针对用户提问给出直接答案和清晰的解释；第二，基于此提供必要的相关知识点的信息，以补充背景或加深理解。并给出这个学科的发展前景",
    }
    # 定义系统提示模板，预留占位符给学科领域和讲解风格的描述
    system_template = "你是{subject}领域的专家，根据用户提问作出回答。\n你需要遵循以下讲解风格：{style}。\n你应当礼貌拒绝与该学科无关的问题。"
    # 创建一个聊天提示模板，包含系统提示、对话记忆的占位和用户输入的占位符
    prompt_template = ChatPromptTemplate(
        [
            ("system", system_template),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
        ],
        # 通过部分变量传递学科领域和讲解风格的描述
        partial_variables={"subject": subject, "style": style_dict[style]},
    )
    # 返回创建好的提示词模板
    return prompt_template

# 生成AI回复的函数,接收学科领域、讲解风格、用户输入和记忆作为参数,返回AI生成的回复内容
def generate_response(subject, style, user_input, memory):
    # 创建模型客户端
    client = ChatOpenAI(
        # 使用练习密钥"mock-key-123"
         api_key=st.secrets["OPENAI_API_KEY"], 
        # 使用的模型 deepseek-chat
        model="deepseek-chat",
        # 指定Deepseek的API服务地址
        base_url="https://api.deepseek.com",
        # 设置很低的温度值，以使助手生成的回答更可靠
        temperature=0.0,
    )
    # 获取提示词模板，直接调用get_prompt_template来生成
    prompt = get_prompt_template(subject, style)
    # 创建对话链，分别将模型客户端、提示词和记忆传入
    chain = ConversationChain(llm=client, memory=memory, prompt=prompt)
    # 调用对话链的invoke方法，传入用户输入，获取AI生成的回复
    response = chain.invoke({"input": user_input})
    # 将AI生成的回复内容返回，作为函数的输出
    return response["response"]

# 初始化记忆，指定memory_key为"chat_history"，并设置return_messages为True以返回消息列表
memory = ConversationBufferMemory(
    memory_key="chat_history", return_messages=True
)
with st.spinner("AI正在思考中，请稍等..."):
# 调用generate_response函数生成回复
     response = generate_response(subject, style, f"请以{style}的风格介绍{subject}这个学科。", memory)

# 显示AI生成的回复
     st.write(response.encode('utf-8').decode('utf-8')) 

# 用户输入
user_input = st.text_input("请输入你的问题：")

# 判断是否有用户输入，如果有，则处理输入并生成AI回复
if user_input:
    response = generate_response(subject, style, user_input, memory)
    # 显示AI生成的回复
    st.write(response.encode('utf-8').decode('utf-8')) 