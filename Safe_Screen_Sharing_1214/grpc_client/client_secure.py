# client_secure.py
import grpc
import cv2
import json
import sys 
from pathlib import Path

current_dir = Path(__file__).resolve().parent
sys.path.append(str(current_dir))

import image_analysis_pb2
import image_analysis_pb2_grpc

SERVER_IP = 'localhost'
PORT = 8765

class GrpcClient:
    def __init__(self, server_ip=SERVER_IP, port=PORT):

        # 인증서 읽기
        crt_path = current_dir / 'server.crt'
        if not crt_path.exists():
            print(f"[CLIENT ERROR] 인증서 파일이 없습니다: {crt_path}")
            return
        
        with open(crt_path, 'rb') as f:
            root_certificates = f.read()

        # SSL 자격 증명 생성
        credentials = grpc.ssl_channel_credentials(root_certificates=root_certificates)

        self.channel = grpc.secure_channel(f'{server_ip}:{port}', credentials)
        self.stub = image_analysis_pb2_grpc.ImageAnalysisStub(self.channel)
        print(f"[Client] {server_ip}:{port} 서버에 연결됨\n")

    def request_analysis(self, image, settings=None):
        """
        서버에 이미지 압축해 전송 & 좌표 응답 받기
        
        :param image: 전달할 이미지
        :param settings: settings.json, 선택한 것들
        """
        if image is None:
            return []
        
        # 이미지 인코딩 (JPG 압축, 품질 90)
        retval, buffer = cv2.imencode('.jpg', image, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not retval:
            return []
        
        image_bytes = buffer.tobytes()        
        
        settings_json = json.dumps(settings) if settings else "{}"

        # 요청
        req = image_analysis_pb2.FrameRequest(
            image_data=image_bytes,
            settings_json=settings_json
        )

        try:
            # gRPC 동기 호출 (응답 올 때까지 Block)
            response = self.stub.ProcessFrame(req)
            
            # 결과 변환
            results = []
            for r in response.regions:
                results.append((r.x, r.y, r.w, r.h, r.type))
            return results
            
        except grpc.RpcError as e:
            # 타임아웃이나 연결 실패 시
            print(f"[Client Error] gRPC 통신 실패: {e}")
            return []