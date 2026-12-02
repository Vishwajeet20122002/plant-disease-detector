"""
Predict the disease of a single leaf image from the command line.

Usage:
    python predict.py --image path/to/leaf.jpg
"""

import argparse
from utils.preprocess import load_trained_model, load_class_map, predict_image, format_disease_name
from utils.remedies import get_remedy


def main():
    parser = argparse.ArgumentParser(description="Predict plant disease from an image")
    parser.add_argument("--image", required=True, help="Path to a leaf image")
    parser.add_argument("--model", default="model/best_model.keras")
    parser.add_argument("--img-size", type=int, default=160)
    args = parser.parse_args()

    print("Loading model...")
    model = load_trained_model(args.model)
    class_map = load_class_map()

    top1_label, top1_conf, top_results = predict_image(
        model, class_map, args.image, img_size=args.img_size, top_k=3
    )

    print(f"\nPredicted class : {format_disease_name(top1_label)}")
    print(f"Confidence      : {top1_conf:.2f}%")
    print(f"Care suggestion : {get_remedy(top1_label)}")

    print("\nTop-3 predictions:")
    for i, (label, conf) in enumerate(top_results, start=1):
        print(f"  {i}. {format_disease_name(label):<35} {conf:.2f}%")


if __name__ == "__main__":
    main()
