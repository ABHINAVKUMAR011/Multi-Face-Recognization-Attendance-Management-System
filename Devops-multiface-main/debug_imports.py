print('starting debug imports')
try:
    print('import fastapi')
    import fastapi
    print('fastapi ok')
except Exception as e:
    print('fastapi import failed:', e)

try:
    print('import uvicorn')
    import uvicorn
    print('uvicorn ok')
except Exception as e:
    print('uvicorn import failed:', e)

try:
    print('import insightface')
    import insightface
    print('insightface ok')
except Exception as e:
    print('insightface import failed:', e)

try:
    print('import onnxruntime')
    import onnxruntime
    print('onnxruntime ok')
except Exception as e:
    print('onnxruntime import failed:', e)

try:
    print('import cv2')
    import cv2
    print('cv2 ok')
except Exception as e:
    print('cv2 import failed:', e)

try:
    print('import numpy')
    import numpy as np
    print('numpy ok')
except Exception as e:
    print('numpy import failed:', e)

print('debug imports complete')
