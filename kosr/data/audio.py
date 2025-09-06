import soundfile as sf
import numpy as np
import torch

def load_audio(path, sr=16000, out_tensor=True):
    ext = path.split('.')[-1].lower()
    
    if ext == 'pcm':
        try:
            sig = np.memmap(path, dtype='h', mode='r').astype('float32')
        except:
            with open(path, 'rb') as f:
                buf = f.read()
                if len(buf) % 2 == 1:
                    buf = buf[:-1]
                sig = np.frombuffer(buf, dtype='int16').astype('float32')
    else:
        sig, sr = sf.read(path, samplerate=sr)
        
    if out_tensor:
        return torch.FloatTensor(sig), sr
    else:
        return sig, sr