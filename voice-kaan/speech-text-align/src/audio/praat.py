"""Praat wrapper for audio analysis."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import parselmouth
from parselmouth.praat import call
from tqdm import tqdm


def main() -> None:
    """Main function."""
    audio_path = "data/clones_output_3.wav"
    snd = parselmouth.Sound(audio_path)
    snd = snd.extract_part(from_time=0.0, to_time=5.0)

    plt.figure()
    plt.plot(snd.xs(), snd.values.T)
    plt.xlim([snd.xmin, snd.xmax])
    plt.xlabel("time [s]")
    plt.ylabel("amplitude")
    plt.savefig("sound.png")  # , or plt.savefig("sound.pdf")

    # Plot spectrogram
    plt.subplot(3, 1, 2)
    spectrogram = snd.to_spectrogram()
    X, Y = spectrogram.x_grid(), spectrogram.y_grid()
    sg_db = 10 * np.log10(spectrogram.values)
    plt.pcolormesh(X, Y, sg_db, shading="auto", cmap="inferno")
    plt.title("Spectrogram")
    plt.xlabel("Time [s]")
    plt.ylabel("Frequency [Hz]")

    # manipulation = call(snd, "To Manipulation", 0.01, 75, 600)
    # pitch_tier = call(manipulation, "Extract pitch tier")
    # print(pitch_tier)
    pitch = snd.to_pitch()
    pitch_values = pitch.selected_array["frequency"]
    pitch_values[pitch_values == 0] = np.nan
    print(pitch_values)

    # Usage example
    audio_path = "data/audio/2014/1/Waters Corporation_Audio Transcript_2014-07-22_English_35466024 (2).mp3"
    formant_values = get_formant_values(snd)

    # Plot formant values
    plt.figure()
    times, f1_values, f2_values, f3_values = zip(*formant_values)
    plt.plot(times, f1_values, label="F1")
    plt.plot(times, f2_values, label="F2")
    plt.plot(times, f3_values, label="F3")
    plt.xlabel("Time [s]")
    plt.ylabel("Frequency [Hz]")
    plt.legend()
    plt.savefig("formants.png")

    # Print formant values
    for time, f1, f2, f3 in formant_values:
        print(f"Time: {time:.3f}, F1: {f1:.2f}, F2: {f2:.2f}, F3: {f3:.2f}")


def get_formant_values(sound):
    # Extract the formant object
    # Take the first 5 seconds of the sound to extract formants
    f0min = 75
    f0max = 300
    pointProcess = call(sound, "To PointProcess (periodic, cc)", f0min, f0max)
    formants = call(sound, "To Formant (burg)", 0.0025, 5, 5000, 0.025, 50)
    numPoints = call(pointProcess, "Get number of points")

    formant_values = []

    times = []
    f1_values, f2_values, f3_values = [], [], []
    for point in tqdm(range(1, numPoints + 1), desc="Extracting formants"):
        t = call(pointProcess, "Get time from index", point)
        f1 = call(formants, "Get value at time", 1, t, "Hertz", "Linear")
        f2 = call(formants, "Get value at time", 2, t, "Hertz", "Linear")
        f3 = call(formants, "Get value at time", 3, t, "Hertz", "Linear")
        times.append(t)
        f1_values.append(f1)
        f2_values.append(f2)
        f3_values.append(f3)

    return times, f1_values, f2_values, f3_values


def analyze_audio(audio_path):
    # Load the audio file
    sound = parselmouth.Sound(audio_path)

    # Plot waveform
    plt.figure(figsize=(15, 10))
    plt.subplot(3, 1, 1)
    plt.plot(sound.xs(), sound.values.T)
    plt.title("Waveform")
    plt.xlabel("Time [s]")
    plt.ylabel("Amplitude")

    # Plot spectrogram
    plt.subplot(3, 1, 2)
    spectrogram = sound.to_spectrogram()
    X, Y = spectrogram.x_grid(), spectrogram.y_grid()
    sg_db = 10 * np.log10(spectrogram.values)
    plt.pcolormesh(X, Y, sg_db, shading="auto", cmap="inferno")
    plt.title("Spectrogram")
    plt.xlabel("Time [s]")
    plt.ylabel("Frequency [Hz]")

    # Extract and plot pitch
    plt.subplot(3, 1, 3)
    pitch = call(sound, "To Pitch", 0.0, 75, 600)
    pitch_values = pitch.selected_array["frequency"]
    pitch_values[pitch_values == 0] = np.nan  # Handle unvoiced segments
    plt.plot(pitch.xs(), pitch_values, "b", label="Pitch")
    plt.title("Pitch")
    plt.xlabel("Time [s]")
    plt.ylabel("Frequency [Hz]")

    plt.tight_layout()
    plt.show()

    # Extract formants
    formant = call(sound, "To Formant (burg)", 0.0, 5.0, 5500, 0.025, 50.0)
    formant_values = {"F1": [], "F2": [], "F3": []}
    times = sound.xs()
    for time in times:
        f1 = call(formant, "Get value at time", 1, time, "Hertz", "Linear")
        f2 = call(formant, "Get value at time", 2, time, "Hertz", "Linear")
        f3 = call(formant, "Get value at time", 3, time, "Hertz", "Linear")
        formant_values["F1"].append(f1)
        formant_values["F2"].append(f2)
        formant_values["F3"].append(f3)

    # Extract intensity
    intensity = call(sound, "To Intensity", 75, 0.0, "yes")
    intensity_values = call(intensity, "Down to Matrix").values[0]

    # Extract duration
    duration = sound.duration

    return {
        "formant_values": formant_values,
        "intensity_values": intensity_values,
        "duration": duration,
    }


def main2() -> None:
    # Usage example
    audio_path = "data/clones_output_3.wav"
    results = analyze_audio(audio_path)

    print(f"Duration: {results['duration']:.3f} seconds")
    print(
        "Formant Values (first few):",
        {k: v[:5] for k, v in results["formant_values"].items()},
    )
    print("Intensity Values (first few):", results["intensity_values"][:5])


if __name__ == "__main__":
    main()
