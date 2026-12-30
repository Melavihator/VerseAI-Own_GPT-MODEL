# VerseAI-Own_GPT-MODEL

<h2>https://huggingface.co/datasets/DanFosing/public-domain-poetry -- link to dataset poem.json</h2>

<h2>Folder Structure</h2>

VerseAI/
│
├── database/
│   └── poem.json
│
├── dataset/
│
├── models/
│
├── model.py
├── preprocess.py
├── train.py
├── app.py
└── requirements.txt

<h4>Steps To Follow</h4>
> 1. python preprocess.py -> this creates dataset/
├── train.txt
└── val.txt
> 2. python train.py  -> train gpt model
> 3. Check the new folder structure
      models/
        ├── poetry_gpt.pth
        ├── vocab.json
        ├── loss_history.json
        └── loss_graph.png
> 4. python -m streamlit run app.py launch the app
