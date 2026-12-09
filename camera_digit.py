import cv2
import torch
import torch.nn as nn
import torch.nn.functional as functional
import numpy as np
from torchvision import transforms


# =========================
# 1. Select device
# =========================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# =========================
# 2. CNN model
# =========================

class CNN(nn.Module):

    def __init__(self, in_channels, num_classes):

        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=8,
            kernel_size=3,
            padding=1
        )

        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2
        )

        self.conv2 = nn.Conv2d(
            in_channels=8,
            out_channels=16,
            kernel_size=3,
            padding=1
        )

        self.fc1 = nn.Linear(
            16 * 7 * 7,
            num_classes
        )

    def forward(self, x):

        x = functional.relu(self.conv1(x))
        x = self.pool(x)

        x = functional.relu(self.conv2(x))
        x = self.pool(x)

        x = x.reshape(
            x.shape[0],
            -1
        )

        x = self.fc1(x)

        return x

    def preprocess(self, gray):
        """Return a 28x28 MNIST-style image, or None if no digit is found."""
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        # Reject a blank page (nothing much darker than the paper)
        if np.median(blur) - blur.min() < 50:
            return None

        # Invert + binarise: ink becomes white, paper becomes black
        _, binary = cv2.threshold(
            blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Largest blob that is tall enough and not touching the ROI border
        H, W = binary.shape
        n, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
        valid = [
            i for i in range(1, n)
            if stats[i, 0] > 0 and stats[i, 1] > 0
            and stats[i, 0] + stats[i, 2] < W
            and stats[i, 1] + stats[i, 3] < H
            and stats[i, 3] > 0.15 * H
        ]
        if not valid:
            return None
        best = max(valid, key=lambda i: stats[i, cv2.CC_STAT_AREA])

        # Isolate the digit, thicken the strokes, crop tightly
        mask = (labels == best).astype(np.uint8) * 255
        k = max(3, max(stats[best, 2], stats[best, 3]) // 20)
        mask = cv2.dilate(mask, np.ones((k, k), np.uint8))
        x, y, w, h = cv2.boundingRect(mask)
        digit = mask[y:y+h, x:x+w]

        # Scale the longest side to 20 px, keeping the aspect ratio
        scale = 20 / max(w, h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        digit = cv2.resize(digit, (nw, nh), interpolation=cv2.INTER_AREA)

        canvas = np.zeros((28, 28), np.uint8)
        top, left = (28 - nh) // 2, (28 - nw) // 2
        canvas[top:top+nh, left:left+nw] = digit

        # Shift the centre of mass to the middle
        m = cv2.moments(canvas)
        M = np.float32([[1, 0, 14 - m["m10"] / m["m00"]],
                        [0, 1, 14 - m["m01"] / m["m00"]]])
        return cv2.warpAffine(canvas, M, (28,28))


# =========================
# 3. Load trained model
# =========================

model = CNN(
    in_channels=1,
    num_classes=10
).to(device)

model.load_state_dict(
    torch.load(
        "NumberDetectCNN.pth",
        map_location=device
    )
)

model.eval()

print("Model loaded!")


# =========================
# 4. Image preprocessing
# =========================

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((28, 28)),
    transforms.ToTensor()
])


# =========================
# 5. Open camera
# =========================

camera = cv2.VideoCapture(0)

while True:

    ret, frame = camera.read()

    if not ret:
        print("Cannot open camera")
        break

    # Get frame dimensions
    height, width, _ = frame.shape

    # Create a square region in the center
    size = int(min(height, width) * 0.5)

    x1 = (width - size) // 2
    y1 = (height - size) // 2

    roi = frame[
        y1:y1 + size,
        x1:x1 + size
    ]

    # Convert to grayscale
    gray = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2GRAY
    )

    digit = model.preprocess(gray)
    prediction = "-"

    if digit is not None:
        image = torch.from_numpy(digit).float().div(255)
        image = image[None, None].to(device)   # shape [1, 1, 28, 28]

        with torch.no_grad():
            probs = functional.softmax(model(image), dim=1)
            conf, idx = probs.max(dim=1)

        prediction = f"{idx.item()} ({conf.item():.0%})"

        # Debug view: exactly what the CNN sees
        cv2.imshow("CNN input", cv2.resize(
            digit, (280, 280), interpolation=cv2.INTER_NEAREST))

    # Draw ROI
    cv2.rectangle(
        frame,
        (x1, y1),
        (x1 + size, y1 + size),
        (0, 255, 0),
        2
    )

    # Display prediction
    cv2.putText(
        frame,
        f"Prediction: {prediction}",
        (30, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        (0, 255, 0),
        3
    )

    # Show camera
    cv2.imshow(
        "MNIST Digit Recognition",
        frame
    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


camera.release()
cv2.destroyAllWindows()