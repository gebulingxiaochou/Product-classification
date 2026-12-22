import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.runner.predict import *


app: FastAPI = FastAPI(
    title="商品分类服务",
    description="基于Bert的商品分类服务"
)


@app.get("/")
def say_hello():
    return "Hello Uvicorn"


class PredictRequest(BaseModel):
    """商品分类的请求
    """

    description: str | list[str] = Field(
        ...,
        description="待分类的商品描述",
        examples=[
            "苹果笔记本电脑",
            ["华为手机", "蒙牛纯牛奶"]
        ]
    )


@app.post("/predict")
def predict_product(request: PredictRequest) -> Predict:
    return predict(request.description)


if __name__ =="__main__":
    uvicorn.run(
        app=app,
        host="127.0.0.1",
        port=8000
    )
