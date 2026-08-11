from databricks.sdk import WorkspaceClient

from openai import OpenAI
 
w = WorkspaceClient(host="https://adb-7488500312027058.18.azuredatabricks.net")
 
token = w.config.token
if not token:
    auth_headers = w.config.authenticate()
    if "Authorization" in auth_headers:
        token = auth_headers["Authorization"].split(" ")[1]

client = OpenAI(
    api_key=token,
    base_url=f"{w.config.host}/serving-endpoints",
)
 
completion = client.chat.completions.create(

    model="databricks-qwen3-next-80b-a3b-instruct",

    max_tokens=1024,

    messages=[

        {"role": "user", "content": "Hello!"},

        {"role": "assistant", "content": "Hello! How can I assist you today?"},

        {"role": "user", "content": "What is Databricks?"},

    ],

)
 
print(completion.choices[0].message.content)
 