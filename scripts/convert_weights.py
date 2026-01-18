import argparse

from src.yolo.model import make_yolov3_model
from src.yolo.weights import WeightReader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-classes", type=int, default=80)
    args = parser.parse_args()

    model = make_yolov3_model(num_classes=args.num_classes)
    reader = WeightReader(args.weights)
    reader.load_weights(model)
    model.save(args.output)
    print(f"Saved Keras weights to {args.output}")


if __name__ == "__main__":
    main()
