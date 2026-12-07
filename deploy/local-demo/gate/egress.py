"""The gate's outbound firewall: nftables rules in the gate container's own network namespace (nothing on this computer
changes). Set over netlink with the standard library, because the image has no nft program and none is downloaded.

What may leave the gate, and nothing else (IPv4 and IPv6):

- answers on connections somebody opened to the gate (the browser's, the app's);
- the gate itself (127.0.0.1 and its own address: the health check);
- TCP to the Ollama port on this computer's address, and TCP to the app's port at the app's address.

Everything else is dropped at the source: other ports on this computer, other containers, other computers, the internet,
and Docker's own DNS server (127.0.0.11), which would forward lookups outside; the two names the gate needs come from
its hosts file. gate.py sets these as root before it serves anything, then gives up root, so the running gate can't
change them; it refuses to start if they are not in force."""

from __future__ import annotations

import ipaddress
import socket
import struct

# linux/netfilter/nfnetlink.h, nf_tables.h
NETLINK_NETFILTER = 12
SUBSYSTEM = 10  # NFNL_SUBSYS_NFTABLES
BATCH_BEGIN, BATCH_END = 0x10, 0x11
NEWTABLE, NEWCHAIN, NEWRULE = 0, 3, 6
REQUEST, ACK, CREATE, APPEND = 0x1, 0x4, 0x400, 0x800
NLMSG_ERROR = 2
NESTED = 0x8000
IPV4, IPV6 = 2, 10  # NFPROTO_*
LOCAL_OUT = 3  # NF_INET_LOCAL_OUT
DROP, ACCEPT = 0, 1
VERDICT_REGISTER, REGISTER = 0, 1
L4PROTO = 16  # NFT_META_L4PROTO
CT_STATE = 0
ESTABLISHED_OR_RELATED = 0x2 | 0x4
NETWORK_HEADER, TRANSPORT_HEADER = 1, 2
EQUAL, NOT_EQUAL = 0, 1
TCP = 6
TABLE, CHAIN = "gate", "out"


def _attr(kind: int, data: bytes) -> bytes:
    length = 4 + len(data)
    return struct.pack("=HH", length, kind) + data + b"\0" * (-length % 4)


def _nest(kind: int, *children: bytes) -> bytes:
    return _attr(kind | NESTED, b"".join(children))


def _text(kind: int, value: str) -> bytes:
    return _attr(kind, value.encode() + b"\0")


def _number(kind: int, value: int) -> bytes:
    return _attr(kind, struct.pack(">I", value))


def _expression(name: str, *attributes: bytes) -> bytes:
    return _nest(1, _text(1, name), _nest(2, *attributes))


def _load(base: int, offset: int, length: int) -> bytes:
    return _expression("payload", _number(1, REGISTER), _number(2, base), _number(3, offset), _number(4, length))


def _equals(value: bytes, operator: int = EQUAL) -> bytes:
    return _expression("cmp", _number(1, REGISTER), _number(2, operator), _nest(3, _attr(1, value)))


def _accept() -> bytes:
    return _expression("immediate", _number(1, VERDICT_REGISTER), _nest(2, _nest(2, _number(1, ACCEPT))))


def _answers() -> list[bytes]:
    """ct state established,related (the state is kept in this computer's own byte order)."""
    return [_expression("ct", _number(1, REGISTER), _number(2, CT_STATE)),
            _expression("bitwise", _number(1, REGISTER), _number(2, REGISTER), _number(3, 4),
                        _nest(4, _attr(1, struct.pack("=I", ESTABLISHED_OR_RELATED))), _nest(5, _attr(1, bytes(4)))),
            _equals(bytes(4), NOT_EQUAL), _accept()]


def _to(address: str, port: int | None = None) -> list[bytes]:
    """Destination is this one address, and with port, TCP to that port."""
    rule = [_load(NETWORK_HEADER, 16, 4), _equals(ipaddress.IPv4Address(address).packed)]
    if port is not None:
        rule += [_expression("meta", _number(1, REGISTER), _number(2, L4PROTO)), _equals(bytes([TCP])),
                 _load(TRANSPORT_HEADER, 2, 2), _equals(struct.pack(">H", port))]
    return rule + [_accept()]


def rules(ollama: tuple[str, int], app: tuple[str, int], own: str) -> list[list[bytes]]:
    """ollama: (this computer's address, its port); app: (the app's address, its port); own: the gate's address."""
    return [_answers(), _to("127.0.0.1"), _to(own), _to(*ollama), _to(*app)]


def _message(kind: int, family: int, body: bytes, flags: int, number: int, resource: int = 0) -> bytes:
    content = struct.pack("=BB", family, 0) + struct.pack(">H", resource) + body
    return struct.pack("=IHHII", 16 + len(content), kind, flags, number, 0) + content


def batch(ipv4_rules: list[list[bytes]]) -> tuple[bytes, set[int]]:
    """One atomic change: a table per family whose output chain drops everything, and IPv4's exceptions. Returns it
    with the numbers of the messages the kernel must acknowledge."""
    messages, numbers = [_message(BATCH_BEGIN, 0, b"", REQUEST, 0, SUBSYSTEM)], set()

    def add(kind: int, family: int, body: bytes, flags: int = 0):
        number = len(messages)
        numbers.add(number)
        messages.append(_message(SUBSYSTEM << 8 | kind, family, body, REQUEST | ACK | CREATE | flags, number))

    for family in (IPV4, IPV6):
        add(NEWTABLE, family, _text(1, TABLE))
        add(NEWCHAIN, family, _text(1, TABLE) + _text(3, CHAIN)
            + _nest(4, _number(1, LOCAL_OUT), _number(2, 0)) + _number(5, DROP) + _text(7, "filter"))
    for rule in ipv4_rules:
        add(NEWRULE, IPV4, _text(1, TABLE) + _text(2, CHAIN) + _nest(4, *rule), APPEND)
    messages.append(_message(BATCH_END, 0, b"", REQUEST, len(messages), SUBSYSTEM))
    return b"".join(messages), numbers


def restrict(ollama: tuple[str, int], app: tuple[str, int], own: str) -> None:
    """Put the rules in force in this network namespace (needs CAP_NET_ADMIN), or raise OSError."""
    change, waiting = batch(rules(ollama, app, own))
    with socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, NETLINK_NETFILTER) as netlink:
        netlink.settimeout(5)
        netlink.sendto(change, (0, 0))
        while waiting:
            data = netlink.recv(65536)
            while len(data) >= 16:
                length, kind, _flags, number, _port = struct.unpack_from("=IHHII", data)
                if kind == NLMSG_ERROR:
                    error = struct.unpack_from("=i", data, 16)[0]
                    if error:
                        raise OSError(-error, f"the kernel refused firewall message {number}")
                    waiting.discard(number)
                data = data[(length + 3) & ~3:]


def dropped(address: tuple[str, int]) -> bool:
    """True when this network namespace's firewall stops a packet to the address before it leaves. Asked with one UDP
    datagram, which is told at once; a dropped TCP connection only times out. Nothing is sent when it is dropped."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.sendto(b"", address)
        except PermissionError:
            return True
        except OSError:
            return False
    return False
