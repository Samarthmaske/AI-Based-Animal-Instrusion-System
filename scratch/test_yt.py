import yt_dlp
import cv2
import sys

url = 'https://www.youtube.com/watch?v=MiQe9ob9aDc'
try:
    ydl_opts = {'format': 'bestvideo/best', 'quiet': True}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
        stream_url = info.get('url', None)
        print("Stream URL:", stream_url[:100] + "..." if stream_url else "None")
        
        cap = cv2.VideoCapture(stream_url)
        ret, frame = cap.read()
        print("Frame read success:", ret)
        cap.release()
except Exception as e:
    print("Error:", e)
