from moviepy import VideoFileClip, ImageSequenceClip
from PIL import Image
import numpy as np
import numba as nb
import subprocess
import random
import cv2
import os

# Precompute bayer matrices
BAYER_2X2 = np.array([
    [51,  153], 
    [204, 102]
], dtype= np.uint8)
BAYER_3X3 = np.array([
    [77, 179, 102],
    [153, 26, 230],
    [51, 204, 128]
], dtype= np.uint8)
BAYER_4X4 = np.array([
    [0,  192,  48, 240],
    [128, 64, 176, 112],
    [32, 224,  16, 208],
    [160, 96, 144,  80]
], dtype= np.uint8)

# 2x2 dithering
@nb.njit(fastmath= True, cache= True)
def dither_2x2_numba(img):
    height, width = img.shape
    output = np.empty((height, width), dtype= np.uint8)  # Pre-allocate memory
    
    for y in range(height):
        for x in range(width):
            threshold_val = BAYER_2X2[y & 1, x & 1]
            output[y, x] = 255 if img[y, x] > threshold_val else 0
            
    return output

# 3x3 dithering
@nb.njit(fastmath= True, cache= True)
def dither_3x3_numba(img):
    height, width = img.shape
    output = np.empty((height, width), dtype= np.uint8)
    
    for y in range(height):
        for x in range(width):
            threshold_val = BAYER_3X3[y % 3, x % 3]  # Modulus for 3x3
            output[y, x] = 255 if img[y, x] > threshold_val else 0
            
    return output

# 4x4 dithering
@nb.njit(fastmath= True, cache= True)
def dither_4x4_numba(img):
    height, width = img.shape
    output = np.empty((height, width), dtype= np.uint8)
    
    for y in range(height):
        for x in range(width):
            threshold_val = BAYER_4X4[y % 4, x % 4]  # originally it was y % 4, x % 4, but apparenty y & 3, x & 3 is faster
            output[y, x] = 255 if img[y, x] > threshold_val else 0
            
    return output

def ApplyDithering2x2(image):
    """2x2 ordered dithering"""
    # Ensure correct data type for Numba
    img = np.array(image, dtype= np.uint8)
    dithered = dither_2x2_numba(img)
    return Image.fromarray(dithered)

def ApplyDithering3x3(image):
    """3x3 ordered dithering"""
    img = np.array(image, dtype= np.uint8)
    dithered = dither_3x3_numba(img)
    return Image.fromarray(dithered)

def ApplyDithering4x4(image):
    """3x3 ordered dithering"""
    img = np.array(image, dtype= np.uint8)
    dithered = dither_4x4_numba(img)
    return Image.fromarray(dithered)

def hex2rgb(hex_code):
    """Convert a hex color code to an RGB tuple"""
    hex_code = hex_code.lstrip('#')
    return tuple(int(hex_code[i:i + 2], 16) for i in (0, 2, 4))

def DitherVid(InputVideo, OutputVideo, DarkHex, BrightHex, Detail, DitherType, ProgressCallback= None): # Main func
    # Warm up Numba (prevents 1st-frame delay)
    _ = dither_2x2_numba(np.zeros((2, 2), dtype= np.uint8))
    _ = dither_3x3_numba(np.zeros((3, 3), dtype= np.uint8))
    
    DarkRGB = hex2rgb(DarkHex)
    BrightRGB = hex2rgb(BrightHex)

    # Validate inputs
    for rgb in [DarkRGB, BrightRGB]:
        for c in rgb:
            if not 0 <= c <= 255:
                raise ValueError("RGB values must be between 0 and 255")
    if not 1 <= Detail <= 10:
        raise ValueError("Detail must be between 1 and 10")

    Clip = VideoFileClip(InputVideo)
    fps = Clip.fps
    width, height = Clip.size
    TotalFrames = int(Clip.duration * fps)
    DownscaleFactor = 11 - Detail

    Frames = []

    def ProcessFrame(frame):
        img = Image.fromarray(np.array(frame), mode= 'RGB').convert('L') # grayscale
        Smallimg = img.resize((width // DownscaleFactor, height // DownscaleFactor), Image.BILINEAR)

        if DitherType == "ordered2x2":
            dithered = ApplyDithering2x2(Smallimg)
        elif DitherType == "ordered3x3":
            dithered = ApplyDithering3x3(Smallimg)
        elif DitherType == "ordered4x4":
            dithered = ApplyDithering4x4(Smallimg)
        else:
            dithered = Smallimg.convert('1')

        Pixelated = dithered.resize((width, height), Image.NEAREST)
        BinaryData = np.array(Pixelated)
        RGBdata = np.where(
            BinaryData[..., None],
            np.array(BrightRGB, dtype= np.uint8),
            np.array(DarkRGB, dtype= np.uint8)
        )
        return RGBdata

    for i, frame in enumerate(Clip.iter_frames(fps= fps, dtype= np.uint8)):
        Frames.append(ProcessFrame(frame))

        if ProgressCallback and i % 5 == 0:
            ProgressCallback(i, TotalFrames)

    NewClip = ImageSequenceClip(Frames, fps= fps)

    # Compression
    NewClip.write_videofile(
        OutputVideo,
        codec= 'libx264',
        audio= InputVideo, # Audio copying
        threads= 4,
        preset= 'medium',
        ffmpeg_params= ['-crf', '23'] # Lower = better quality/larger file (18–28 range)
    )
    if ProgressCallback:
        ProgressCallback(TotalFrames, TotalFrames)

def GetRandFrame(InputVideo):
    """Get a random frame from the specified video file"""
    cap = cv2.VideoCapture(InputVideo)
    TotalFrames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if TotalFrames == 0:
        raise ValueError("The video file is empty or cannot be read.")
    
    RandFrameIndex = random.randint(0, TotalFrames - 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, RandFrameIndex)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        raise ValueError("Could not read frame from video.")
    
    return frame

def DitherFrame(InputVideo, DarkHex, BrightHex, Detail, DitherType):
    """Apply dithering to a frame"""
    img = Image.fromarray(cv2.cvtColor(InputVideo, cv2.COLOR_BGR2GRAY))

    DarkRGB = hex2rgb(DarkHex)
    BrightRGB = hex2rgb(BrightHex)

    # Validate inputs
    for rgb in [DarkRGB, BrightRGB]:
        for c in rgb:
            if not 0 <= c <= 255:
                raise ValueError("RGB values must be between 0 and 255")
    if not 1 <= Detail <= 10:
        raise ValueError("Detail must be between 1 and 10")

    # Downscale factor based on Detail level
    DownscaleFactor = 11 - Detail
    SmallImg = img.resize((img.width // DownscaleFactor, img.height // DownscaleFactor), Image.BILINEAR)

    if DitherType == "ordered2x2":
        DitheredImg = ApplyDithering2x2(SmallImg)
    elif DitherType == "ordered3x3":
        DitheredImg = ApplyDithering3x3(SmallImg)
    elif DitherType == "ordered4x4":
        DitheredImg = ApplyDithering4x4(SmallImg)
    else:
        DitheredImg = SmallImg.convert('1')  # Default to binary conversion

    # Convert dithered image to RGB and apply colors
    BinaryData = np.array(DitheredImg)
    RGBdata = np.where(
        BinaryData[..., np.newaxis],
        np.array(BrightRGB, dtype= np.uint8),
        np.array(DarkRGB, dtype= np.uint8)
    )

    # Convert back to PIL Image
    FinalImage = Image.fromarray(RGBdata)

    return FinalImage

def ExportDitheredFrame(InputFrame, OutputPath):
    """Save the dithered IMAGE to the specified output path."""
    if isinstance(InputFrame, Image.Image):
        InputFrame.save(OutputPath)
    else:
        raise ValueError("Input image must be a PIL Image.")