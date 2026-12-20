"""Annotate an image from a fixture or a local YOLO checkpoint."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from PIL import Image, ImageDraw, ImageFont


def select(rows, width, height, threshold):
    if not 0 <= threshold <= 1:
        raise ValueError('Confidence threshold must be in [0,1]')
    result = []
    for name, score, box in rows:
        if not threshold <= score <= 1:
            continue
        x1, y1, x2, y2 = map(round, box)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width-1, x2), min(height-1, y2)
        if x1 >= x2 or y1 >= y2:
            continue
        result.append(dict(label=name, confidence=score, xyxy=[x1,y1,x2,y2],
                           center_px=[(x1+x2)//2, (y1+y2)//2]))
    return result


def demo():
    image = Image.new('RGB', (800, 420), '#102636')
    draw = ImageDraw.Draw(image)
    draw.text((28, 22), 'AGRI4   /   MOCK DATA   /   NO MODEL', fill='white',
              font=ImageFont.load_default(size=22))
    draw.polygon([(90,330),(155,155),(350,85),(720,120),(580,300),(345,370)],
                 fill='#31755d')
    draw.line([(60,355),(720,120)], fill='#9ac797', width=5)
    for x,y in [(400,175),(430,145),(462,183)]:
        draw.ellipse((x-14,y-14,x+14,y+14), fill='#e2af64')
    return image, [('demo_spot', .88, [370,117,495,215]),
                   ('low_score', .15, [100,100,230,220])]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--image', type=Path)
    parser.add_argument('--conf', type=float, default=.4)
    args = parser.parse_args()
    if bool(args.weights) != bool(args.image) or not 0 <= args.conf <= 1:
        parser.error('Provide both weights and image or neither. Use conf in [0,1].')
    elapsed = None
    if args.weights:
        if not args.weights.is_file() or not args.image.is_file():
            parser.error('Local input files required')
        from ultralytics import YOLO
        image = Image.open(args.image).convert('RGB')
        model = YOLO(str(args.weights))
        start = perf_counter()
        result = model.predict(image, device='cpu', conf=args.conf, verbose=False)[0]
        elapsed = round(1000 * (perf_counter()-start), 2)
        rows = [(result.names[int(b.cls.item())], b.conf.item(), b.xyxy[0].tolist())
                for b in result.boxes]
    else:
        image, rows = demo()
    detections = select(rows, *image.size, args.conf)
    draw = ImageDraw.Draw(image)
    for item in detections:
        box = item['xyxy']
        draw.rectangle(box, outline='#ffdd66', width=4)
        draw.text((box[0], max(0, box[1]-26)), f"{item['label']} {item['confidence']:.2f}",
                  font=ImageFont.load_default(size=19), fill='white', stroke_width=2,
                  stroke_fill='#102636')
        x,y = item['center_px']
        draw.ellipse((x-5,y-5,x+5,y+5), fill='white')
    out = Path('outputs')
    out.mkdir(exist_ok=True)
    image.save(out/'annotated.png')
    data = dict(mode='model' if args.weights else 'mock', size=image.size,
                predict_ms=elapsed, detections=detections)
    (out/'result.json').write_text(json.dumps(data, indent=2), encoding='utf8')
    print(data)


if __name__ == '__main__':
    main()
