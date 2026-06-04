"""
Python多进程处理rtmp视频流，并推流
"""

# -*- coding:utf-8 -*-
import os
import sys
import selectors
import socket
import json
import logging

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import (
    RTMP_INPUT_URL, RTMP_OUTPUT_URL,
    SOCKET_HOST, SOCKET_PORT, SOCKET_AUTH_TOKEN,
)

logger = logging.getLogger(__name__)

import threading
import multiprocessing
import subprocess as sp
import time

# 机器上的ros自带的Python环境会影响cv2的import，在你的机器上运行这一删除下行代码
ros_path = '/opt/ros/kinetic/lib/python2.7/dist-packages'
if ros_path in sys.path:
    sys.path.remove(ros_path)
import cv2


class ServerAchieve:
	def __init__(self):

		# selectors I/O复用
		self.mysel = selectors.DefaultSelector()

		# rtmp视频流
		self.cap = cv2.VideoCapture(RTMP_INPUT_URL)

		# socket通信线程
		self.server_tcp_thread = threading.Thread(target=self.connectClient, daemon=True)
		self.server_tcp_thread.start()

		# rtmp视频流读取队列
		self.video_queue = multiprocessing.Queue(maxsize=10)
		#　处理视频数据队列
		self.deal_data_queue = multiprocessing.Queue(maxsize=10)
		
		# 读取视频进程　处理视频进程
		video_process = [multiprocessing.Process(target=self.readVideo),
						 multiprocessing.Process(target=self.dealVideo,)]
						 			
		for process in video_process:
			process.daemon = True
			process.start()
		for process in video_process:
			process.join()


	def readVideo(self):
	    while True:
		    while(self.cap.isOpened()):
	    		ret, frame = self.cap.read()	
	    		if not ret:
	    		    logger.error("Opening camera is failed")
	    		    break
	    		self.video_queue.put(frame)
	    		if self.video_queue.qsize() > 4:
	    			# 当队列中的视频帧超过4帧,将之前入队的帧出队列,保证队列的视频帧是和流媒体服务器实时刷新的
	    			self.video_queue.get()
	    		else:
	    			# 让另一个进程读取图片
	    			time.sleep(0.01)


	def dealVideo(self):		
		rtmpUrl = RTMP_OUTPUT_URL

		# Get video information
		fps = int(self.cap.get(cv2.CAP_PROP_FPS))
		width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
		height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

		# ffmpeg command
		command = ['ffmpeg',
		        '-y',
 		        '-f', 'rawvideo',
		        '-vcodec','rawvideo',
		        '-pix_fmt', 'bgr24',
		        '-r', '7',
		        '-s', "{}x{}".format(width, height),
#		        '-r', str(fps),
		        '-i', '-',        
		        '-pix_fmt', 'yuv420p',
		        '-f', 'flv', 
		        rtmpUrl]
		logger.info("deal Video process!")

		# 管道配置
		# stdin的参数是PIPE，则Popen.stdin是一个可写的对象
		p = sp.Popen(command, stdin=sp.PIPE)


		while True:		
			frame = self.video_queue.get()

			# 使用cv算法对视频进行处理
			# Your code ...

			data_dict = {'data_0':0}

			self.deal_data_queue.put(data_dict)
			if self.deal_data_queue.qsize() > 3:
				self.deal_data_queue.get()
			else:
				time.sleep(0.01)

			p.stdin.write(frame.tostring())


	def socketRead(self, connection, mask):
		empty_dict = {'empty':'empty'}

		result_dict = {'pedestrians_num':'', 'traffic_light_color':'', 
						'people_num':0, 'cars_num':0, 'motors_num':0, 
						'plate_info_list':'', 'data_h':False}
		client_address = connection.getpeername()
		
		client_data = connection.recv(1024)
		if client_data:
			# 可读的客户端 socket 有数据
			if client_data.decode() != "exit":
				if self.deal_data_queue.empty():
					result_json = json.dumps(result_dict)
					connection.sendall(result_json.encode())    # 回馈信息给客户端
				else:
					callback_json = json.dumps(self.deal_data_queue.get())
					connection.sendall(callback_json.encode())    # 回馈信息给客户端
				logger.debug("read ......")
			else:
				# 如果收到客户端发来的exit，则关闭与客户端的连接
				logger.info('closing connection')
				self.mysel.unregister(connection)
				connection.close()

		else:
		    # 如果没有数据，释放连接
		    logger.info('closing connection (no data)')
		    self.mysel.unregister(connection)
		    connection.close()


	def socketAccept(self, sock, mask):
	    # "有新连接的回调"
	    new_connection, addr = sock.accept()
	    logger.info('accept(%s)', addr)
	    new_connection.setblocking(False)

	    # --- authentication handshake ---
	    if SOCKET_AUTH_TOKEN:
	        try:
	            new_connection.setblocking(True)
	            token = new_connection.recv(1024).decode().strip()
	            new_connection.setblocking(False)
	            if token != SOCKET_AUTH_TOKEN:
	                logger.warning('rejected unauthenticated connection from %s', addr)
	                new_connection.close()
	                return
	        except Exception:
	            new_connection.close()
	            return

	    self.mysel.register(new_connection, selectors.EVENT_READ, self.socketRead)
			

	def connectClient(self):
		server_address = (SOCKET_HOST, SOCKET_PORT)
		logger.info('starting up on %s port %s', *server_address)
		server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
		server.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
		server.setblocking(False)
		server.bind(server_address)
		server.listen(5)

		self.mysel.register(server, selectors.EVENT_READ, self.socketAccept)

		while True:
		    logger.debug('waiting for I/O')
		    for key, mask in self.mysel.select(timeout=1):
		        callback = key.data
		        callback(key.fileobj, mask)


if __name__ == '__main__':
	logging.basicConfig(level=logging.INFO)
	sa = ServerAchieve()
