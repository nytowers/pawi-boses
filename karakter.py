"""karakter.py: kinukuha ang boses nina Pawi at Kiko na narinig at inaprubahan sa demo ng VoxCPM2, at itinatabi sa folder na mga-karakter.
Pansamantala lang ang mga link ng demo. Kapag wala na, sabihin sa huling linya na WALA, at kailangang pumili ulit ng boses."""
import pathlib, urllib.request

HERE = pathlib.Path(__file__).resolve().parent / 'mga-karakter'
DEMO = 'https://openbmb-voxcpm-demo.hf.space/gradio_api/file=/tmp/gradio/'
NARINIG = {'pawi': DEMO + 'fe22adc79cf55e126797a936397d9b1d509db475c26f4f1c952899cac7d8509f/tmpwfmbks_9.mp3',
           'kiko': DEMO + '63e0c4a05f25495ade524d08f4c491ddb4b3aba2f416d740966c9121fa94abd3/tmpvtvga195.mp3'}

if __name__ == '__main__':
    HERE.mkdir(exist_ok=True)
    for name, link in NARINIG.items():
        to = HERE / f'{name}.mp3'
        if to.exists():
            continue
        try:
            data = urllib.request.urlopen(urllib.request.Request(link, headers={'User-Agent': 'Mozilla/5.0'}), timeout=90).read()
            if len(data) < 20000 or not (data[:3] == b'ID3' or (data[0] == 0xFF and data[1] & 0xE0 == 0xE0)):
                raise ValueError('hindi ito mp3')
            to.write_bytes(data)
        except Exception as e:
            print(f'{name}: {e}')
    print('HANDA' if all((HERE / f'{n}.mp3').exists() for n in NARINIG) else 'WALA')
