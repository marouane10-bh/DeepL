import argparse
import os
import xml.etree.ElementTree as ET
from pathlib import Path


def convert_voc_to_yolo(xml_path, out_dir, classes):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find("size")
    w = int(size.find("width").text)
    h = int(size.find("height").text)
    label_lines = []
    for obj in root.findall("object"):
        name = obj.find("name").text
        if name not in classes:
            continue
        cls_id = classes.index(name)
        bnd = obj.find("bndbox")
        xmin = float(bnd.find("xmin").text)
        ymin = float(bnd.find("ymin").text)
        xmax = float(bnd.find("xmax").text)
        ymax = float(bnd.find("ymax").text)
        cx = (xmin + xmax) / 2 / w
        cy = (ymin + ymax) / 2 / h
        bw = (xmax - xmin) / w
        bh = (ymax - ymin) / h
        label_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

    out_path = Path(out_dir) / (Path(xml_path).stem + ".txt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(label_lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--xml-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--classes", required=True)
    args = parser.parse_args()

    classes = [line.strip() for line in open(args.classes, "r", encoding="utf-8")]
    xml_dir = Path(args.xml_dir)
    for xml_path in xml_dir.glob("*.xml"):
        convert_voc_to_yolo(xml_path, args.out_dir, classes)


if __name__ == "__main__":
    main()
