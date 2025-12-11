import os
import re
import subprocess
import random
import struct
import imageio_ffmpeg
from google import genai
from google.genai import types

# TTS Voices
TTS_VOICES = ["Aoede", "Puck", "Leda", "Autonoe", "Laomedeia"]

def extract_audio_from_video(video_path, audio_path):
    """Extracts audio from video using ffmpeg."""
    try:
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        command = [
            ffmpeg_exe, '-i', video_path, 
            '-q:a', '0', '-map', 'a', 
            audio_path, '-y'
        ]
        subprocess.run(command, check=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error executing ffmpeg: {e}")
        return False
    except Exception as e:
        print(f"Error extracting audio: {e}")
        return False

def transcribe_with_gemini(audio_path, transcript_path, api_key):
    """Transcribes audio and translates to Indonesian using Gemini."""
    try:
        client = genai.Client(api_key=api_key)
        
        # Upload using the new client
        # Note: Depending on the SDK version, upload might be under files
        # Documentation suggests: client.files.upload(file=...)
        file_ref = client.files.upload(file=audio_path)
        
        prompt = (
            "Transcribe this audio file. Output the result in the following format:\n"
            "Original: [transcription]\n"
            "Translated: [Indonesian translation]\n\n"
            "Ensure both original and translated text are single continuous paragraphs without line breaks."
        )
        
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                types.Content(
                    parts=[
                        types.Part.from_uri(file_uri=file_ref.uri, mime_type=file_ref.mime_type),
                        types.Part.from_text(text=prompt)
                    ]
                )
            ]
        )
        
        # Extract text from response
        # google-genai v0.3+ usually returns an object where .text might be available directly or via candidates
        # Let's inspect safety
        text_result = ""
        if response.text:
             text_result = response.text
        
        with open(transcript_path, 'w') as f:
            f.write(text_result)
        return True
    except Exception as e:
        # Fallback debug
        print(f"Error transcribing audio: {e}")
        return False

def parse_audio_mime_type(mime_type):
    """Parses bits per sample and rate from an audio MIME type string."""
    bits_per_sample = 16
    rate = 24000

    parts = mime_type.split(";")
    for param in parts:
        param = param.strip()
        if param.lower().startswith("rate="):
            try:
                rate = int(param.split("=", 1)[1])
            except Exception:
                pass
        elif param.startswith("audio/L"):
            try:
                bits_per_sample = int(param.split("L", 1)[1])
            except Exception:
                pass

    return {"bits_per_sample": bits_per_sample, "rate": rate}

def convert_to_wav(audio_data, mime_type):
    """Generates a WAV file header for the given audio data and parameters."""
    parameters = parse_audio_mime_type(mime_type)
    bits_per_sample = parameters["bits_per_sample"]
    sample_rate = parameters["rate"]

    num_channels = 1
    data_size = len(audio_data)
    bytes_per_sample = bits_per_sample // 8
    block_align = num_channels * bytes_per_sample
    byte_rate = sample_rate * block_align
    chunk_size = 36 + data_size

    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        chunk_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        num_channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        data_size,
    )
    return header + audio_data

def generate_tts_audio(text, output_path, api_key):
    """Generates TTS audio using Gemini."""
    client = genai.Client(api_key=api_key)
    
    # Select random energetic female voice
    selected_voice = random.choice(TTS_VOICES)
    print(f"Generating TTS with voice: {selected_voice}")
    
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash-preview-tts",
            contents=[
                types.Content(
                   parts=[types.Part.from_text(text=text)]
                )
            ],
            config=types.GenerateContentConfig(
                response_modalities=["audio"],
                system_instruction="Read the text with an energetic and natural tone. Do not sound robotic.",
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(
                            voice_name=selected_voice
                        )
                    )
                )
            )
        )
        
        # Extract audio bytes and mime_type
        audio_bytes = b""
        mime_type = None
        
        if response.candidates and response.candidates[0].content and response.candidates[0].content.parts:
            part = response.candidates[0].content.parts[0]
            if getattr(part, "inline_data", None) and part.inline_data.data:
                audio_bytes = part.inline_data.data
                mime_type = part.inline_data.mime_type
        
        if not audio_bytes:
            print("No audio generated")
            return False
            
        # Ensure WAV format (add header if needed) using logic from examples.py
        if not mime_type or not mime_type.endswith("wav"):
            if not mime_type:
               mime_type = "audio/wav" # Fallback
            audio_bytes = convert_to_wav(audio_bytes, mime_type)
            
        # Save temp file for conversion
        temp_file = output_path + ".tmp"
        with open(temp_file, 'wb') as f:
            f.write(audio_bytes)
            
        # Convert to mp3 using ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        command = [
            ffmpeg_exe, '-i', temp_file,
            '-map', '0:a', output_path, '-y'
        ]
        subprocess.run(command, check=True)
        
        if os.path.exists(temp_file):
            os.remove(temp_file)
            
        return True
        
    except Exception as e:
        print(f"TTS Generation Error: {e}")
        return False

def parse_transcript_content(content):
    """Parses transcript content to extract original and translated text."""
    original_text = ""
    translated_text = ""
    
    original_match = re.search(r"Original:\s*(.*?)(?=Translated:|$)", content, re.DOTALL)
    translated_match = re.search(r"Translated:\s*(.*)", content, re.DOTALL)
    
    if original_match:
        original_text = original_match.group(1).strip().replace('\n', ' ')
    if translated_match:
        translated_text = translated_match.group(1).strip().replace('\n', ' ')
        
    return original_text, translated_text
