import socket, sys
s = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.htons(0x88b5))
s.bind((sys.argv[1], 0))
while True:
    sys.stdout.buffer.write(s.recv(2048)[14:].rstrip(b'\0'))
    sys.stdout.buffer.flush()
