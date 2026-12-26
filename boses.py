"""boses.py: gumagawa ng boses na Tagalog para kina Pawi at Kiko, gamit ang VoxCPM2.

VoxCPM2 (openbmb/VoxCPM2): open source, Apache 2.0, puwede pati pang-negosyo, may Tagalog, at nasusunod ang damdamin ng bawat linya.
Kailangan ng NVIDIA GPU na may mga 8 GB na memory. Walang GPU? Gamitin ang boses-tagalog.ipynb sa Google Colab, kahit sa telepono.

    pip install voxcpm
    python boses.py --subok                   1. gumawa ng 4 na sample ng boses ni Pawi at 4 ni Kiko
    python boses.py --pawi 2 --kiko 3         2. gawin ang lahat ng linya gamit ang mga napili mo

Ang boses 0 (--pawi 0 --kiko 0) ay ang mga nasa folder na mga-karakter, kung meron.
Iba pa:
    --ilan 8              ilang sample ang gagawin ng --subok (kung wala: 4)
    --una 60              ang unang 60 linya lang muna
    --pangalan Miguel     isama ang pangalan ng bata
    --bigkas Huwan        kung paano bigkasin ang pangalan, kung mali ang basa
    --boses-ko a.wav      sariling boses para kay Pawi (5 hanggang 30 segundo, sariling boses mo lang o may pahintulot)
    --sigurado            kung may garalgal: mas mabagal pero mas malinis (para sa lumang GPU gaya ng T4)
    --bahagi 3/16         ang ikatlo lang sa 16 na hati, para sa maraming makina nang sabay
    --suri                pakikinggan ng Whisper ang bawat linya, at uulitin ang mali ang basa (pip install faster-whisper)
    --ulit FILE.json      gawin ulit ang mga linyang nakalista rito ang id, sa ibang paraan
    --listahan            listahan lang ang gagawin mula sa mga nagawa na, walang bagong boses
    --labas FOLDER        kung saan ilalagay (kung wala: ../../pawi/audio/voice-tl)

Puwedeng ihinto at ituloy: ang kulang lang ang gagawin ulit. Inuuna ang mga linyang pinakamadalas marinig, kaya magagamit na ang nagawa kahit hindi pa tapos.
Kapag may binago ka sa js/tl, patakbuhin muna ang make-lines.mjs."""
import argparse, hashlib, inspect, json, os, pathlib, re, shutil, statistics, subprocess, sys, time, unicodedata, wave
from difflib import SequenceMatcher
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
RATE = 24000          # ng mga mp3
VERSION = 1           # itaas para gawin ulit ang lahat

# Ang mga tauhan. Ingles ang paglalarawan, dahil iyon ang naiintindihan ng model.
WHO = {
    'p': dict(name='Pawi', look='A warm, cheerful young Filipina woman, bright and friendly voice, like a kind preschool teacher telling a story',
              hello='Kumusta! Ako si Pawi, ang pagong. Halika, sumama ka sa amin! Lalangoy tayo sa dagat, kakanta, at matututo ng maraming bagong bagay. Handa ka na ba?'),
    'k': dict(name='Kiko', look='A playful, funny cartoon character with a high, squeaky, energetic voice, speaking Tagalog',
              hello="Ako si Kiko, ang alimango! Tingnan mo ang sombrero ko. Ang pogi, 'di ba? Dali, laro na tayo! Gutom na gutom na ako, pero mas gusto kong maglaro!"),
}
# Paano sasabihin ang linya, ayon sa damdamin nito. loud: gaano kalakas ang mp3.
FEEL = {
    'happy': ('happy and friendly, smiling', 1.0), 'excited': ('very excited and cheerful, energetic', 1.0), 'wow': ('amazed, full of wonder', 1.0),
    'curious': ('curious, asking a child a question', 0.95), 'proud': ('proud and warm, praising a child', 1.0), 'silly': ('playful and silly, almost laughing', 1.0),
    'gentle': ('soft, slow and comforting', 0.85), 'worried': ('worried, a little nervous', 0.95), 'sad': ('sad, slow, about to cry', 0.85),
    'scared': ('scared and startled, fast', 1.0), 'mad': ('grumpy and annoyed, but funny', 1.0), 'whisper': ('whispering a secret, very quiet', 0.7),
    'sleepy': ('very sleepy, slow and soft', 0.8),
}


# ---------- Tunog ----------
def pauses(x, rate):
    """The quiet places inside a recording, as (from, to) in samples, and where the talking starts and ends."""
    hop = int(rate * 0.01)
    n = len(x) // hop
    if n < 3:
        return [], 0, len(x)
    loud = np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(1))
    talk = loud > max(loud.max() * 0.045, 1e-4)
    at = np.flatnonzero(talk)
    if not len(at):
        return [], 0, len(x)
    gaps, start = [], None
    for i in range(at[0], at[-1] + 1):
        if not talk[i] and start is None:
            start = i
        if talk[i] and start is not None:
            gaps.append((start * hop, i * hop))
            start = None
    return gaps, at[0] * hop, (at[-1] + 1) * hop


def trim(x, rate):
    _, a, b = pauses(x, rate)
    return x[max(0, a - int(rate * 0.03)):b + int(rate * 0.09)]


def split(x, n, rate):
    """Cuts one recording of n short lines at its n - 1 longest pauses. None when it is not sure."""
    x = trim(x, rate)
    gaps = sorted(pauses(x, rate)[0], key=lambda g: g[0] - g[1])
    size = lambda g: g[1] - g[0]
    if len(gaps) < n - 1 or size(gaps[n - 2]) < rate * 0.12 or (len(gaps) > n - 1 and size(gaps[n - 2]) < size(gaps[n - 1]) * 1.35):
        return None
    cuts = [0] + sorted((a + b) // 2 for a, b in gaps[:n - 1]) + [len(x)]
    parts = [trim(x[a:b], rate) for a, b in zip(cuts, cuts[1:])]
    return None if min(map(len, parts)) < rate * 0.18 else parts


def save(x, rate, loud, path):
    x = trim(np.asarray(x, dtype=np.float32), rate)
    fade = min(int(rate * 0.008), len(x) // 2)
    if fade:
        x = x.copy()
        x[:fade] *= np.linspace(0, 1, fade)
        x[-fade:] *= np.linspace(1, 0, fade)
    x = np.clip(x * min(5.0, 0.89 * loud / max(1e-3, float(np.abs(x).max()))), -1, 1)
    part = path.with_suffix('.part')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 's16le', '-ar', str(rate), '-ac', '1', '-i', 'pipe:0', '-ar', str(RATE), '-b:a', '40k', '-f', 'mp3', str(part)],
                   input=(x * 32767).astype('<i2').tobytes(), check=True)
    part.replace(path)


def save_wav(x, rate, path):
    with wave.open(str(path), 'wb') as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(rate)
        f.writeframes((np.clip(x, -1, 1) * 32767).astype('<i2').tobytes())


# ---------- Ang model ----------
class Boses:
    def __init__(self, safe=False):
        os.environ.setdefault('TQDM_DISABLE', '1')
        try:
            import torch
            from huggingface_hub import snapshot_download
            from voxcpm import VoxCPM
        except ImportError as e:
            sys.exit(f'Kulang ang {e.name}. Patakbuhin muna: pip install voxcpm')
        gpu = torch.cuda.is_available()
        if not gpu:
            print('Walang NVIDIA GPU na nakita, kaya CPU ang gagamitin. Napakabagal nito. Mas mabuti ang boses-tagalog.ipynb sa Google Colab.', flush=True)
        self.torch, self.gpu = torch, gpu
        print('Nilo-load ang VoxCPM2 (mga 5 GB, sa unang beses lang)...', flush=True)
        folder = pathlib.Path(snapshot_download('openbmb/VoxCPM2'))
        if not gpu:  # most processors can only pretend to have bfloat16 as well
            self.load(VoxCPM, self.light(folder, 'float32'))
            return self.hurry()
        # The model wants bfloat16. Older GPUs, like the free T4 of Colab, can only pretend to have that, which is slow. They are fast in float16.
        if gpu and not safe and torch.cuda.get_device_capability()[0] < 8:
            try:
                self.load(VoxCPM, self.light(folder, 'float16'))
                if self.fine():
                    print('Mabilis na paraan (float16) ang gamit.', flush=True)
                    return
                print('May garalgal sa mabilis na paraan, kaya sa siguradong paraan na lang.', flush=True)
            except Exception as e:
                print(f'Hindi gumana ang mabilis na paraan ({e}), kaya sa siguradong paraan na lang.', flush=True)
            self.model = None
            torch.cuda.empty_cache()
        self.load(VoxCPM, folder)

    def load(self, VoxCPM, folder):
        self.model = VoxCPM.from_pretrained(str(folder), load_denoiser=False, optimize=self.gpu)
        tts = self.model.tts_model
        self.rate, make, kept = int(tts.sample_rate), tts.build_prompt_cache, {}

        def once(**voice):  # the voice to copy is the same for all lines, so listening to it once is enough
            key = json.dumps(voice, sort_keys=True)
            if key not in kept:
                kept[key] = make(**voice)
            return kept[key]
        tts.build_prompt_cache = once
        self.can = set(inspect.signature(getattr(self.model, '_generate', self.model.generate)).parameters)

    def hurry(self):
        """Without a GPU: finds out whether using every thread is faster than using every core."""
        took, words = {}, 'Kumusta! Ako si Pawi.'
        self.say(words, WHO['p']['look'])
        for n in sorted({self.torch.get_num_threads(), os.cpu_count() or 1}):
            self.torch.set_num_threads(n)
            start = time.time()
            x = self.say(words, WHO['p']['look'])
            took[n] = (time.time() - start) / max(0.5, len(x) / self.rate)
        self.torch.set_num_threads(min(took, key=took.get))
        print('Segundo ng paggawa sa bawat segundo ng boses, ayon sa dami ng thread:', {n: round(t, 1) for n, t in took.items()}, flush=True)

    @staticmethod
    def light(folder, kind):
        """The same model with another number type in its settings."""
        new = HERE / f'VoxCPM2-{kind}'
        new.mkdir(exist_ok=True)
        for f in folder.iterdir():
            to = new / f.name
            if f.name == 'config.json':
                to.write_text(json.dumps({**json.loads(f.read_text('utf-8')), 'dtype': kind, 'max_length': 1024}), 'utf-8')  # room for about 2 minutes, far more than any line needs
            elif not to.exists():
                to.symlink_to(f.resolve())
        return new

    def fine(self):
        """Is this speech? Not empty, a believable length, and loud and quiet in turns, which noise is not."""
        words = 'Kumusta! Ako si Pawi. Ang saya ko, nandito ka! Halika, laro tayo.'
        x = self.say(words, WHO['p']['look'])
        if not self.sound(x) or miss(x, self.rate, words) > 2.5:
            return False
        hop = int(self.rate * 0.02)
        loud = np.sqrt((x[:len(x) // hop * hop].reshape(-1, hop) ** 2).mean(1))
        return bool(np.percentile(loud, 90) > 5 * max(np.percentile(loud, 10), 1e-5))

    @staticmethod
    def sound(x):
        return bool(len(x) and np.isfinite(x).all() and np.abs(x).max() > 0.01)

    def say(self, words, how, voice=None, seed=1):
        """Says the words the way that how describes. voice is a recording to copy the voice from."""
        self.torch.manual_seed(seed)
        extra = {'seed': seed, 'retry_badcase': False, 'max_len': 20 + int((0.35 + len(words) / 13) * 3 / 0.16)}  # a line is at most three times too long
        extra = {k: v for k, v in extra.items() if k in self.can}
        if voice:
            extra['reference_wav_path'] = str(voice)
        wav = self.model.generate(text=f'({how}){words}', cfg_value=2.0, inference_timesteps=10, **extra)
        return np.asarray(wav, dtype=np.float32).reshape(-1)

    def careful(self, words, how, voice, ear=None, who='p', seeds=(1, 2, 3)):
        """Tries again when a line is much too short or much too long, or when other words are heard: then something was left out or made up.
        Gives the best recording and what was heard in it. None when nothing came out."""
        best, off, note = None, 1e9, None
        for seed in seeds:
            x = self.say(words, how, voice, seed)
            if not self.sound(x):
                continue
            x = trim(x, self.rate)
            m = miss(x, self.rate, words)
            like, heard = ear.listen(x, self.rate, words, how) if ear else (1, '')
            if m + 4 * (1 - like) < off:
                best, off, note = x, m + 4 * (1 - like), [round(like, 2), heard]
            if len(seeds) > 3:  # it was wrong before, so now only a really good one will do
                if ear and like >= 0.9 and m < 1.6:
                    break
            elif m < 2.2 and (not ear or ear.fine(like, words, who)):
                break
        return best, note


def miss(x, rate, words):
    """How far the length of a recording is from what these words should take. 1 is just right."""
    sec, want = len(x) / rate, 0.35 + len(words) / 13
    return max(sec / want, want / max(sec, 0.01))


# ---------- Pagsusuri ----------
NUMBERS = 'sero isa dalawa tatlo apat lima anim pito walo siyam sampu labingisa labindalawa labintatlo labingapat labinlima labinganim labimpito labingwalo labinsiyam dalawampu'.split()


def letters(text):
    text = re.sub(r'\d+', lambda m: NUMBERS[int(m[0])] if int(m[0]) < len(NUMBERS) else m[0], text.lower())
    return re.sub(r'[^a-z]', '', unicodedata.normalize('NFD', text))


class Tainga:
    """Listens to the recordings with Whisper, and compares what it hears with the words of the line."""
    def __init__(self):
        from faster_whisper import WhisperModel
        self.model, self.before = WhisperModel('small', device='cpu', compute_type='int8'), {'p': [], 'k': []}

    def listen(self, x, rate, words, how):
        """How much of the words can be heard, from 0 to 1, and what was heard."""
        step = rate // 16000
        if step * 16000 == rate:
            x = x[:len(x) // step * step].reshape(-1, step).mean(1)
        else:
            x = np.interp(np.arange(0, len(x), rate / 16000), np.arange(len(x)), x)
        parts, _ = self.model.transcribe(x.astype(np.float32), language='tl', temperature=0, condition_on_previous_text=False, without_timestamps=True)
        heard = ' '.join(p.text.strip() for p in parts)
        like = SequenceMatcher(None, letters(words), letters(heard), autojunk=False).ratio()
        aloud = [w for w in re.findall('[a-z]{4,}', how) if w in heard.lower() and w not in words.lower()]
        return like * 0.3 if len(aloud) > 1 else like, heard  # it must do what how says, not read it to the child

    def fine(self, like, words, who):
        """Whisper makes mistakes too, more with the squeaky voice of Kiko and with very short lines. So a line is only wrong when it is far below the others."""
        if len(letters(words)) < 14:
            return True
        self.before[who].append(like)
        usual = statistics.median(self.before[who])
        return like >= (min(0.6, max(0.35, 0.7 * usual)) if len(self.before[who]) >= 8 else 0.5)


def slug(text):
    return re.sub(r'[^a-z0-9]+', '-', unicodedata.normalize('NFD', text.lower()))[:34].strip('-')


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--subok', action='store_true')
    a.add_argument('--ilan', type=int, default=4)
    a.add_argument('--pawi', type=int, default=1)
    a.add_argument('--kiko', type=int, default=1)
    a.add_argument('--una', type=int, default=0)
    a.add_argument('--pangalan', default='')
    a.add_argument('--bigkas', default='')
    a.add_argument('--boses-ko', dest='mine', default='')
    a.add_argument('--sigurado', action='store_true')
    a.add_argument('--bahagi', default='1/1')
    a.add_argument('--suri', action='store_true')
    a.add_argument('--ulit', default='')
    a.add_argument('--listahan', action='store_true')
    a.add_argument('--labas', default='')
    o = a.parse_args()
    if not o.listahan and not shutil.which('ffmpeg'):
        sys.exit('Kailangan ang ffmpeg: https://ffmpeg.org/download.html')
    out = pathlib.Path(o.labas) if o.labas else HERE.parent.parent / 'pawi' / 'audio' / 'voice-tl'
    if not o.labas and not out.parent.exists():
        sys.exit(f'Hindi makita ang app sa {out.parent.parent}. Itabi ang voice-maker sa folder na pawi, o gamitin ang --labas FOLDER')
    out.mkdir(parents=True, exist_ok=True)
    try_dir = (out if o.labas else HERE) / 'mga-sample'

    if o.subok:
        b = Boses(o.sigurado)
        try_dir.mkdir(exist_ok=True)
        for who, w in WHO.items():
            for n in range(1, o.ilan + 1):
                save_wav(trim(b.say(w['hello'], w['look'], seed=n * 11), b.rate), b.rate, try_dir / f'{w["name"].lower()}-{n}.wav')
                print('Tapos ang', f'{w["name"].lower()}-{n}.wav', flush=True)
        print(f'\nPakinggan ang mga file sa {try_dir}. Tapos, halimbawa: python boses.py --pawi 2 --kiko 3')
        return

    voice = {'p': pathlib.Path(o.mine) if o.mine else try_dir / f'pawi-{o.pawi}.wav', 'k': try_dir / f'kiko-{o.kiko}.wav'}
    for who, n in (('p', o.pawi), ('k', o.kiko)):
        kept = HERE / 'mga-karakter' / f'{WHO[who]["name"].lower()}.mp3'
        if n == 0 and kept.exists() and not voice[who].exists():
            voice[who] = kept
    for f in voice.values():
        if not f.exists():
            sys.exit(f'Wala pa ang {f.name}. Patakbuhin muna: python boses.py --subok')
    mark = {who: hashlib.sha1(f.read_bytes()).hexdigest()[:8] for who, f in voice.items()}

    name = re.sub(r"[^\w' .-]", '', o.pangalan).strip()[:14]
    lines = []
    for l in json.loads((HERE / 'lines-tl.json').read_text('utf-8')):
        if 'NAME' in l['id']:
            if not name:
                continue
            l['id'], l['words'] = l['id'].replace('NAME', name.lower()), l['words'].replace('NAME', o.bigkas or name)
        l['file'] = f"{l['who']}-{slug(l['id'][2:])}-{hashlib.sha1(json.dumps([l['id'], l['words'], l['feel'], mark[l['who']], VERSION] + ['sigurado'] * o.sigurado).encode()).hexdigest()[:6]}.mp3"
        lines.append(l)
    if o.una:
        lines = lines[:o.una]
    again = set(json.loads(pathlib.Path(o.ulit).read_text('utf-8'))) if o.ulit else set()
    todo, heard = [l for l in lines if l['id'] in again or not (again or (out / l['file']).exists())], {}
    print(f'{len(lines)} linya, {len(todo)} ang gagawin.', flush=True)

    def write_list():
        done = {l['id']: l['file'] for l in lines if (out / l['file']).exists()}
        old = out / 'list.js'
        if old.exists():  # keep the recordings that you added yourself, like "p|~laugh"
            for key, f in re.findall(r'"([pk]\|[^"]+)"\s*:\s*("[^"]+"|\[[^\]]*\])', re.sub(r'/\*.*?\*/', '', old.read_text('utf-8'), flags=re.S)):
                if not re.search(r'-[0-9a-f]{6}\.mp3', f):
                    done.setdefault(key, json.loads(f))
        old.write_text('/* Gawa ng boses.py. Ang bawat linya nina Pawi (p) at Kiko (k), at ang sound file nito. */\nself.PAWI_VOICE_TL = ' + json.dumps(done, ensure_ascii=False, indent=1) + ';\n', 'utf-8')
        return len(done)

    def write_heard():
        if o.suri:
            (out / f'suri-{o.bahagi.split("/")[0]}.json').write_text(json.dumps(heard, ensure_ascii=False, indent=1), 'utf-8')

    if o.listahan:
        for f in sorted(out.glob('suri-*.json'), key=lambda f: int(f.stem[5:])):
            heard.update(json.loads(f.read_text('utf-8')))
        kept = {l['id']: heard[l['id']] for l in lines if l['id'] in heard}
        like = [h[1] for h in kept.values() if len(h) > 1]
        if like:
            (out / 'suri.json').write_text(json.dumps(kept, ensure_ascii=False, indent=1), 'utf-8')
            print(f'Ayon sa Whisper, {statistics.median(like):.0%} ang karaniwang tugma ng narinig at nakasulat. Wala pang kalahati: {sum(n < 0.5 for n in like)} linya.')
        print(f'{write_list()} ang may boses na. Kulang: {sum(len(l["words"]) + 8 for l in todo)} letra.')
        return
    if todo:
        # A very short line sounds better in company: a few with the same feeling are said in one go, and then cut apart.
        groups, waiting = [], {}
        for l in todo:
            if l['id'] in again or len(l['words']) > 18 or not re.fullmatch(r'[^.!?,]+[.!?]', l['words']):
                groups.append([l])
                continue
            g = waiting.get((l['who'], l['feel']))
            if g is not None and len(g) < 5:
                g.append(l)
            else:
                waiting[l['who'], l['feel']] = g = [l]
                groups.append(g)
        part, of = map(int, o.bahagi.split('/'))
        groups = groups[part - 1::of]  # the order is kept, so every machine starts with the lines that are heard most
        todo = [l for g in groups for l in g]
        b, ear = Boses(o.sigurado), Tainga() if o.suri else None
        size = lambda g: sum(len(l['words']) + 8 for l in g)
        done, work, left, start, empty = 0, 0, sum(map(size, groups)), time.time(), 0
        for n, g in enumerate(groups):
            who, (how, loud) = g[0]['who'], FEEL[g[0]['feel']]
            x, note = b.say(' ... '.join(l['words'] for l in g), how, voice[who]) if len(g) > 1 else None, None
            parts = split(x, len(g), b.rate) if x is not None and b.sound(x) else None
            if parts and any(miss(p, b.rate, l['words']) > 2 for p, l in zip(parts, g)):
                parts = None  # cut in the wrong place
            if parts and ear:
                words = ' '.join(l['words'] for l in g)
                note = ear.listen(x, b.rate, words, how)
                parts = parts if ear.fine(note[0], words, who) else None
                note = [round(note[0], 2), note[1]]
            for i, l in enumerate(g):
                one, one_note = (parts[i], note) if parts else b.careful(l['words'], how, voice[who], ear, who, (4, 5, 6, 7) if l['id'] in again else (1, 2, 3))
                if one is None:
                    empty += 1
                    if empty > 20 and empty > done / 4:
                        sys.exit('Halos walang lumalabas na boses. Subukan ulit nang may --sigurado.')
                    continue
                save(one, b.rate, loud, out / l['file'])
                heard[l['id']] = [l['words'], *(one_note or [])]
                done += 1
            work, left = work + size(g), left - size(g)
            if n < 12 or n % 12 == 11:
                write_list()
                write_heard()
            print(f'\r{done} sa {len(todo)}, mga {max(1, round((time.time() - start) / work * left / 60))} minuto pa   ', end='', flush=True)
    total = write_list()
    write_heard()
    keep = {l['file'] for l in lines}
    if not o.una:
        for f in out.glob('[pk]-*.mp3'):
            if re.search(r'-[0-9a-f]{6}\.mp3$', f.name) and f.name not in keep:
                f.unlink()
    sw = out.parent.parent / 'sw.js'
    if sw.exists():  # so that phones pick up the new voices
        sw.write_text(re.sub(r"const VERSION = '[^']*'", f"const VERSION = 'pawi-{hashlib.sha1((out / 'list.js').read_bytes()).hexdigest()[:8]}'", sw.read_text('utf-8')), 'utf-8')
    print(f'\nTapos na. {total} linya ang may boses sa {out}. Buksan ulit ang app.')


if __name__ == '__main__':
    main()
