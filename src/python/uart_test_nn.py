import serial
import os
import random
import cv2
import numpy as np
import struct
import time
import sys


def main():
    # ----------------------------
    # Read COM port argument (Windows)
    # ----------------------------
    if len(sys.argv) == 3 and sys.argv[1] == "-port":
        port = sys.argv[2]
    else:
        port = "COM4"
        print("[INFO] Using default port:", port)

    # ----------------------------
    # Image size
    # ----------------------------
    dims = (10, 10)

    # ----------------------------
    # Windows dataset path (FIXED)
    # ----------------------------
    base_dir = r"E:\FPGA_AI\FPGA_AI\src\python\MNIST_Dataset_JPG\MNIST_JPG_testing"

    if not os.path.exists(base_dir):
        print("[ERROR] Dataset path does not exist!")
        print("[ERROR] Path:", base_dir)
        return

    # ----------------------------
    # Read labels 0–9
    # ----------------------------
    available_labels = [
        d for d in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, d))
    ]

    if not available_labels:
        print("[ERROR] No label folders found!")
        return

    # ----------------------------
    # Open serial port (Windows)
    # ----------------------------
    try:
        ser = serial.Serial(
            port=port,
            baudrate=115200,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=1
        )
    except serial.SerialException as e:
        print("[ERROR] Serial open failed:", e)
        return

    print("[INFO] Serial opened on", port)
    print("[INFO] Sending LABEL + IMAGE (Ctrl+C to stop)\n")

    try:
        while True:
            # ----------------------------
            # Random label & image
            # ----------------------------
            label_str = random.choice(available_labels)
            label = int(label_str)

            img_dir = os.path.join(base_dir, label_str)
            img_name = random.choice(os.listdir(img_dir))
            img_path = os.path.join(img_dir, img_name)

            # ----------------------------
            # Image preprocessing
            # ----------------------------
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, dims)
            img = img.astype(np.float32) / 255.0

            print("Label:", label,
                  "Filename:", img_name,
                  "Port:", port)

            # ----------------------------
            # SEND LABEL (1 byte)
            # ----------------------------
            ser.write(struct.pack("B", label))
            time.sleep(0.01)

            # ----------------------------
            # SEND IMAGE (100 float32)
            # ----------------------------
            for y in range(dims[1]):
                for x in range(dims[0]):
                    ser.write(struct.pack("f", img[y][x]))

            print("[INFO] Sent successfully\n")
            time.sleep(1)

    except KeyboardInterrupt:
        print("\n[INFO] Stopped by user")

    finally:
        ser.close()
        print("[INFO] Serial closed")


if __name__ == "__main__":
    main()
