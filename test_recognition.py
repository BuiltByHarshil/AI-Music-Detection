
from song_recognition import recognize_song

result = recognize_song("data/test_song.mp3")

if result:
    print("\nSong recognized successfully!")
    print("Title:", result["title"])
    print("Artist:", result["artist"])
    print("Confidence:", result["confidence"], "%")
    print("Recording ID:", result["recording_id"])
else:
    print("No matching song found.")
