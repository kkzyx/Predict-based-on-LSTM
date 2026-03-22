from flask import Flask,render_template, session, request
import pandas as pd
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
import os
import uuid
from flask import send_from_directory
import model4

app = Flask(__name__)
UPLOAD_FOLDER = '/path/to/uploads'
global file
file = pd.read_csv("data/shuju1.csv")


@app.route("/")
def index():
    return render_template("index.html")
@app.route("/upload", methods=['POST'])
def upload_file():
    if request.method == "POST":
        global file
        file = pd.read_csv(request.files['file'])
        df1 = file['close'].tolist()
        df2 = file['open'].tolist()
        df3 = file['high'].tolist()
        df4 = file['low'].tolist()
        df5 = file['volume'].tolist()
        df0 = file['date'].tolist()
        return render_template("show.html", x=df0, y1=df1, y2=df2, y3=df3, y4=df4, y5=df5)
@app.route("/show.html")
def show():
    global file
    df1 = file['close'].tolist()
    df2 = file['open'].tolist()
    df3 = file['high'].tolist()
    df4 = file['low'].tolist()
    df5 = file['volume'].tolist()
    df0 = file['date'].tolist()
    return render_template("show.html", x=df0, y1=df1, y2=df2, y3=df3, y4=df4, y5=df5)

@app.route("/index.html")
def index2():
    return render_template("index.html")
@app.route("/yuce.html")
def yuce():
    global file
    result = model4.LSTM(file)
    result_list = result.values.tolist()
    print(result_list)
    return render_template("yuce.html",y=result_list)
@app.route("/shuoming.html")
def shuoming():
    return render_template("shuoming.html")

if __name__ == '__main__':
    app.run(debug=True)