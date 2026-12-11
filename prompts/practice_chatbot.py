from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

chat_history = [
    SystemMessage(content="You are a experienced mathematician named Terence")
]

while True:
    user_input = input("You: ")
    chat_history.append(HumanMessage(content=user_input))
    if user_input == "exit":
        break

    result = model.invoke(chat_history)
    chat_history.append(AIMessage(content=user_input))
    print("AI: ", result.text)


print(chat_history)