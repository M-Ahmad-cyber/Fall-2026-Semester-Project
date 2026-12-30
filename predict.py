"""UC-4: python predict.py photo.jpg"""
import sys
from model import load_model, predict

if len(sys.argv) != 2:
    sys.exit("Usage: python predict.py photo.jpg")
try:
    r = predict(sys.argv[1], load_model())
except (FileNotFoundError, ValueError) as e:
    sys.exit(str(e))
print(f"Temperature : {r['temp']:.1f} °C")
print(f"Humidity    : {r['hum']:.0f} %")
print(f"Wind speed  : {r['wind_low']:.0f}–{r['wind_high']:.0f} km/h")
print(f"Sunlight    : {r['sun']}")
print("These are estimates, not measurements.")
