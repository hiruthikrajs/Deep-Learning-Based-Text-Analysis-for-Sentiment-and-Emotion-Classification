# MoodDetection presentation GUI

Open this copied folder in VS Code. In its terminal, run:

    .venv/bin/python gui.py

The local page opens automatically; if it does not, open the URL printed in the terminal. Keep the terminal running while presenting. Press Ctrl+C there to stop the server.

Enter a message or select an example, then choose Analyze mood. The first analysis can take time while the model loads. The local prediction and class probabilities come from the existing project model.

"Also ask Gemini" is optional and sends the message to Google. It requires the Gemini configuration described in README.md. With it unchecked, analysis uses only the local model.

This GUI adds gui.py and gui.html without replacing main.py. It uses the existing project environment and model files.
