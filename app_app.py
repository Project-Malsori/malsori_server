from flask import Flask, request, jsonify
from flask_cors import CORS
from model_loader import model_loader
import os
import traceback
import wave

app = Flask(__name__)
CORS(app)

@app.route("/api/stt", methods=['POST'])
def stt_api():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file part'}), 400
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400
        if file:
            file_path = os.path.join('./test_files/', file.filename)
            file.save(file_path)
            
            # 파일 정보 확인
            with open(file_path, 'rb') as f:
                data = f.read()
            file_size = len(data)
            duration = file_size / (16000 * 2)  # 16-bit PCM, 16000Hz 가정
            print(f"Received file size: {file_size} bytes")
            print(f"Estimated duration: {duration} seconds")
            
            predict = model_loader.evaluate_audio(file_path)
            return jsonify({'filename': file.filename, 'transcript': predict[0]}), 200
    except Exception as e:
        print(f"An error occurred: {str(e)}")
        print(traceback.format_exc())
        return jsonify({'error': str(e)}), 500

if __name__ == "__main__":
    if not os.path.exists('./test_files/'):
        os.makedirs('./test_files/')
    
    model_loader.load_model()
    app.run(host='0.0.0.0', port=80, debug=True)