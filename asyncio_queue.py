import asyncio
import random
import openai
from utils import settings

api_key = settings.OPENAI_API_KEY
base_url = settings.BASE_URL
async_client = openai.AsyncOpenAI(api_key=api_key, base_url=base_url)

async def chat(message):
    response = await async_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=message
    )
    answer = response.choices[0].message.content
    print(answer)
    return answer

def update_message(old_messages=None, assistant_answer=None, new_user_prompt=None):
    messages = old_messages
    messages += [
        {'role': 'assistant', 'content': assistant_answer},
        {'role': 'user', 'content': new_user_prompt}
    ]
    return messages

async def task(queue: asyncio.Queue, message):
    answer = await chat(message)
    new_message = update_message(old_messages=message, assistant_answer=answer, new_user_prompt='再加1呢')
    if len(message) < 10:
        await queue.put(task(queue, new_message))

async def process_queue(queue: asyncio.Queue):
    while True:
        task = await queue.get()
        if task is None:
            break
        await task
        queue.task_done() # 标记任务完成

async def main():
    queue = asyncio.Queue()
    message1 = [{'role': 'user', 'content': '1加9等于几'}]
    message2 = [{'role': 'user', 'content': '1加99等于几'}]
    task1 = task(queue, message1)
    task2 = task(queue, message2)
    await queue.put(task1)
    await queue.put(task2)
    worker = asyncio.create_task(process_queue(queue))
    await queue.join()  # 等待队列中的所有任务完成
    await queue.put(None) # 结束信号
    await worker

if __name__ == '__main__':
    asyncio.run(main())
