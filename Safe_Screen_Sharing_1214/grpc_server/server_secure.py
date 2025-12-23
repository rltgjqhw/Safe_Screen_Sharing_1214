# server_secure.py
import sys
from pathlib import Path
import time
from concurrent import futures
import grpc
import cv2
import numpy as np
import json
import signal

current_dir = Path(__file__).resolve().parent
sys.path.append(str(current_dir.parent))
sys.path.append(str(current_dir))

import image_analysis_pb2
import image_analysis_pb2_grpc

from engine.core.face_detector import FaceDetector
from engine.core.ocr_blur import detect_and_blur_sensitive_data, shutdown_ocr


PORT = 8765

class ImageAnalysisServicer(image_analysis_pb2_grpc.ImageAnalysisServicer):
    def __init__(self):
        # 얼굴 인식 모델 로딩
        self.face_detector = FaceDetector()

        # ocr은 내부에서 함

    def ProcessFrame(self, request, context):
        t0 = time.time()
        
        try:
            # 설정 파싱
            settings = json.loads(request.settings_json) if request.settings_json else {}

            # 이미지 디코딩
            nparr = np.frombuffer(request.image_data, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if img is None:
                raise ValueError("이미지 디코딩 실패")
            
            detected_regions = []

            # 얼굴 인식
            if settings.get("use_face_detector", False):
                faces = self.face_detector.detect_faces(img)

                for (x, y, w, h, type) in faces:
                    detected_regions.append(image_analysis_pb2.Region(x=x, y=y, w=w, h=h, type=type))

            # 텍스트 개인정보
            if settings.get("blur_sensitive_text", False):
                text_results = detect_and_blur_sensitive_data(img, settings)
                
                for region in text_results:
                    x, y, w, h = region[:4]
                    detected_regions.append(image_analysis_pb2.Region(x=x, y=y, w=w, h=h, type="text"))

            t1 = time.time()
            print(f"[Server] 처리 시간: {(t1 - t0) * 1000:.2f}ms, 발견된 영역: {len(detected_regions)}\n")
            
            return image_analysis_pb2.RegionResponse(regions=detected_regions)
        
        except Exception as e:
            print(f"[Server Error] {e}")
            return image_analysis_pb2.RegionResponse(regions=[])

def serve():

    # 키 파일 & 인증서 읽기
    with open(current_dir / 'server.key', 'rb') as f:
        private_key = f.read()
    with open(current_dir / 'server.crt', 'rb') as f:
        certificate_chain = f.read()

    # 서버 자격증명 생성
    server_credentials = grpc.ssl_server_credentials(((private_key, certificate_chain),))

    
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    image_analysis_pb2_grpc.add_ImageAnalysisServicer_to_server(ImageAnalysisServicer(), server)
    

    
    server.add_secure_port(f'[::]:{PORT}', server_credentials)
    print(f"[Server] {PORT} 포트에서 서버 시작")
    
    server.start()
    
    def handle_sigterm(*args):
        print("\n[Server] 서버 중지...")

        # 서버 종료 - 5초 대기(처리 중인 작업 끝내기)
        done_event = server.stop(grace=5) 
        done_event.wait(5)

        # OCR 리소스 정리
        shutdown_ocr(wait=True)

        print("[Server] 서버 종료 완료!")
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_sigterm) # ctrl+c 눌렀을 때
    signal.signal(signal.SIGTERM, handle_sigterm) # kill 명령 등
    
    server.wait_for_termination()

if __name__ == '__main__':
    serve()