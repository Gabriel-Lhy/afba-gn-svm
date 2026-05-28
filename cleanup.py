import os, shutil

base = r"C:\Users\Administrator\Desktop\OH-WorkSpace\李灏宇2023104271-ICS2"
targets = [
    ".idea", ".venv", "说明.txt",
    "paper_like_fig1_mnist01.png", "paper_like_fig2_splice.png",
    "t10k-images.idx3-ubyte", "t10k-labels.idx1-ubyte",
    "train-images.idx3-ubyte", "train-labels.idx1-ubyte",
]

for t in targets:
    path = os.path.join(base, t)
    try:
        if os.path.isdir(path):
            shutil.rmtree(path)
        elif os.path.isfile(path):
            os.remove(path)
        print(f"✅ Deleted: {t}")
    except FileNotFoundError:
        print(f"⏭  Already gone: {t}")
    except Exception as e:
        print(f"❌ {t}: {e}")
