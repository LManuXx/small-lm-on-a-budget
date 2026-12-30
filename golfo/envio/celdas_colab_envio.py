# ==== CELDA A: montar Drive y empaquetar lo que necesito para el envío (no publica nada) ====
from google.colab import drive, files
drive.mount('/content/drive')
import os, json, zipfile, glob
R = '/content/drive/MyDrive/parametro-mini-golfo/resultados'
run = f'{R}/r5_s101'
for ck in ['ck_010', 'ck_025', 'ck_050', 'ck_075', 'ck_100']:
    fs = sorted(os.listdir(f'{run}/{ck}'))
    print(ck, fs)
    assert 'model.safetensors' in fs and 'modeling_r5.py' in fs and 'tokenizer.json' in fs, f'falta algo en {ck}'
with zipfile.ZipFile('/content/r5_envio.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in ['resumen.json', 'receta.json', 'log.jsonl']:
        z.write(f'{run}/{f}', f'r5_s101/{f}')
    for ck in ['ck_010', 'ck_025', 'ck_050', 'ck_075', 'ck_100']:
        z.write(f'{run}/{ck}/config.json', f'r5_s101/{ck}/config.json')
    for f in glob.glob(f'{R}/eval-r5_s101/**/*', recursive=True):
        if os.path.isfile(f):
            z.write(f, os.path.relpath(f, R))
print(json.load(open(f'{run}/resumen.json')))
files.download('/content/r5_envio.zip')

# ==== CELDA B: subir los pesos a Hugging Face (PÚBLICO) — solo cuando lo apruebes ====
from huggingface_hub import notebook_login
notebook_login()   # pegas TU token de escritura en el recuadro; no lo compartas con nadie

# ==== CELDA C ====
from huggingface_hub import HfApi
REPO = 'TU_USUARIO_HF/r5-minigolfo-s101'   # <- cambia TU_USUARIO_HF
api = HfApi()
api.create_repo(REPO, repo_type='model', private=False, exist_ok=True)
info = api.upload_folder(
    repo_id=REPO, folder_path=run,
    allow_patterns=['ck_*/*', 'resumen.json', 'receta.json', 'log.jsonl'],   # sin resume.pt (estado del optimizador)
    commit_message='R5 minigolfo s101: cortes ck_010 … ck_100 (EMA, safetensors)')
print('repo:', REPO)
print('revision:', info.oid)
print(sorted(api.list_repo_files(REPO, revision=info.oid)))
