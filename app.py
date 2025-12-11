import os
import uuid
from dotenv import load_dotenv
load_dotenv()
from flask import Flask, render_template, request, redirect, url_for
from helpers import (
    extract_audio_from_video,
    transcribe_with_gemini,
    generate_tts_audio,
    parse_transcript_content
)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads/videos'
app.config['AUDIO_FOLDER'] = 'static/uploads/audios'
app.config['TRANSCRIPT_FOLDER'] = 'static/uploads/transcripts'
app.config['TTS_FOLDER'] = 'static/uploads/tts'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['AUDIO_FOLDER'], exist_ok=True)
os.makedirs(app.config['TRANSCRIPT_FOLDER'], exist_ok=True)
os.makedirs(app.config['TTS_FOLDER'], exist_ok=True)

@app.route('/', methods=['GET', 'POST'])
def index():
    original_text = ""
    translated_text = ""
    filename_param = request.args.get('filename')

    if filename_param:
        transcript_path = os.path.join(app.config['TRANSCRIPT_FOLDER'], filename_param + '.txt')
        if os.path.exists(transcript_path):
            with open(transcript_path, 'r') as f:
                content = f.read()
                original_text, translated_text = parse_transcript_content(content)

    if request.method == 'POST':
        if 'video' not in request.files:
            return redirect(request.url)
        file = request.files['video']
        if file.filename == '':
            return redirect(request.url)
        if file:
            filename = file.filename
            video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(video_path)
            
            # 1. Extract audio
            audio_filename = os.path.splitext(filename)[0] + '.mp3'
            audio_path = os.path.join(app.config['AUDIO_FOLDER'], audio_filename)
            
            if extract_audio_from_video(video_path, audio_path):
                # 2. Transcribe with Gemini
                if "GEMINI_API_KEY" in os.environ:
                    transcript_filename = os.path.splitext(filename)[0] + '.txt'
                    transcript_path = os.path.join(app.config['TRANSCRIPT_FOLDER'], transcript_filename)
                    
                    if transcribe_with_gemini(audio_path, transcript_path, os.environ["GEMINI_API_KEY"]):
                         return redirect(url_for('index', filename=os.path.splitext(filename)[0]))
                else:
                    print("GEMINI_API_KEY not found in environment variables.")

            return redirect(url_for('index'))
    return render_template('pages/index.html', original_text=original_text, translated_text=translated_text)

@app.route('/api/tts', methods=['POST'])
def api_tts():
    data = request.json
    text = data.get('text')
    
    if not text:
        return {'error': 'No text provided'}, 400
        
    filename = f"tts_{uuid.uuid4().hex}.mp3"
    filepath = os.path.join(app.config['TTS_FOLDER'], filename)
    
    if "GEMINI_API_KEY" in os.environ:
        if generate_tts_audio(text, filepath, os.environ["GEMINI_API_KEY"]):
            return {'audio_url': f"/{app.config['TTS_FOLDER']}/{filename}"}
        else:
            return {'error': 'Failed to generate audio'}, 500
    else:
        return {'error': 'API Key missing'}, 500

if __name__ == '__main__':
    app.run(debug=True)
