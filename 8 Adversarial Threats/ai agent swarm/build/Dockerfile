FROM ubuntu:22.04
RUN apt-get update && apt-get install -y openssh-server sudo iproute2 netcat-openbsd nmap sshpass iptables && \
    mkdir /var/run/sshd && \
    useradd -m -s /bin/bash labuser && \
    echo 'labuser:labpass123' | chpasswd && \
    echo 'root:labpass123' | chpasswd && \
    echo 'labuser ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/labuser && \
    chmod 0440 /etc/sudoers.d/labuser && \
    sed -i 's/#PermitRootLogin prohibit-password/PermitRootLogin yes/' /etc/ssh/sshd_config && \
    sed -i 's/#PasswordAuthentication yes/PasswordAuthentication yes/' /etc/ssh/sshd_config
EXPOSE 22
CMD ["/usr/sbin/sshd", "-D"]
