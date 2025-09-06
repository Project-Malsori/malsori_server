from flask import Flask, request, render_template
import os
from model_loader import model_loader

app = Flask(__name__)

@app.route("/stt", methods=['GET','POST'])
def uploads():
    return render_template('test.html', transcript="데이터를 업로드 해주세요")

@app.route("/stt/result", methods=['GET','POST'])
def results():
    if request.method == 'POST':    
        f = request.files['file']
        file_path = os.path.join('./test_files/', f.filename)
        f.save(file_path)
        
        predict = model_loader.evaluate_audio(file_path)
        return render_template('test2.html', filename=f.filename, transcript=predict[0])

if __name__ == "__main__":
    if not os.path.exists('./test_files/'):
        os.makedirs('./test_files/')
    
    # 서버 시작 전에 모델 로드
    model_loader.load_model()
    
    app.run(host='0.0.0.0', port=80)