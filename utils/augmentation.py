import albumentations as A
import cv2
import matplotlib.pyplot as plt

def generate_realistic_augmentation(input_path):
    image = cv2.imread(input_path)
    if image is None:
        raise FileNotFoundError(f"Immagine non trovata: {input_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    transform = A.Compose([
        # Geometriche: varianza di orientamento telecamera
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),

        # Lighting: cambi di luce solare/nuvole
        A.RandomBrightnessContrast(
            brightness_limit=0.15,
            contrast_limit=0.0,
            p=1.0
        ),
        A.RandomToneCurve(scale=0.1, p=1.0),

        # Environment (Critico): torbidità dell'acqua e sedimento
        A.Blur(blur_limit=(3, 5), p=1.0),
        A.GaussNoise(std_range=(0.0, 0.05), p=1.0),
    ])

    transformed = transform(image=image)["image"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(image)
    axes[0].set_title("Originale")
    axes[0].axis("off")

    axes[1].imshow(transformed)
    axes[1].set_title("Augmentation (1 esempio)")
    axes[1].axis("off")

    plt.tight_layout()
    plt.show()

    output = cv2.cvtColor(transformed, cv2.COLOR_RGB2BGR)
    cv2.imwrite("augmented_result.jpg", output)
    print("Immagine salvata in: augmented_result.jpg")

    output = cv2.cvtColor(transformed, cv2.COLOR_RGB2BGR)
    cv2.imwrite("augmented_result_2.jpg", output)
    print("Immagine salvata in: augmented_result_2.jpg")

if __name__ == "__main__":
    img_path = "../images/DatasetSelection.jpg"
    generate_realistic_augmentation(img_path)
