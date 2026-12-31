"""Unit tests for aw5d_lcd.

Pure-logic tests (packet building, usage math, env parsing) — no device or sysfs
needed, so they run anywhere. Run with:

    python3 -m unittest discover -s tests        # or: just test
"""

import os
import sys
import unittest
import tempfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import aw5d_lcd as a  # noqa: E402


class LevelplayTest(unittest.TestCase):
    def test_cycle(self):
        expected = ("0700000309000003", "0701000005000101", "0702000204000000",
                    "0703030500000600", "0704000909000100")
        frames = a.reports(a.LEVELPLAY, 5, 3500, 39)
        self.assertEqual(frames, tuple(bytes.fromhex(x) + bytes(56) for x in expected))
        self.assertEqual(a.reports(a.PRODUCT_ID, 5, 3500, 39), (a.build_packet(5, 3500, 39),))

    def test_limits(self):
        frames = a.reports(a.LEVELPLAY, 100, 11000, 105)
        self.assertEqual(frames[0][3:8], bytes.fromhex("09 09 90 00 0c"))
        self.assertEqual(frames[1][3:7], bytes.fromhex("09 09 00 06"))
        self.assertEqual(frames[3][2:7], bytes.fromhex("09 09 09 09 09"))
        self.assertEqual(a.gauge(0, 20, 90, 12), 0)
        self.assertEqual(a.gauge(5, 20, 90, 12), 1)

    def test_writes(self):
        frames = a.reports(a.LEVELPLAY, 5, 3500, 39)
        with mock.patch.object(a.os, "write", return_value=64) as write, \
                mock.patch.object(a.time, "sleep") as sleep:
            a.write_reports(4, frames)
            self.assertEqual(write.call_args_list, [mock.call(4, f) for f in frames])
            self.assertEqual(sleep.call_args_list, [mock.call(0.015)] * 4)
            write.return_value = 63
            with self.assertRaises(OSError):
                a.write_reports(4, frames)

    def test_skip_keyboard_and_unsupported_pid(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(a, "HID_ROOT", Path(directory)):
            for index, interface in enumerate(("00", "01")):
                node = Path(directory) / f"hidraw{index}"
                dev = node / "device"
                dev.mkdir(parents=True)
                (node / "bInterfaceNumber").write_text(interface)
                (dev / "uevent").write_text("HID_ID=0003:00003402:00000406")
                (dev / "report_descriptor").write_bytes(bytes.fromhex("06 01 ff 09 01 a1 01 85 07"))
            self.assertEqual(a.find_hidraw(), "/dev/hidraw1")
            (dev / "report_descriptor").write_bytes(b"")
            self.assertIsNone(a.find_hidraw())
            (dev / "uevent").write_text("HID_ID=0003:00003402:00000405")
            self.assertIsNone(a.find_hidraw())




class BuildPacketTest(unittest.TestCase):
    def test_golden_idle_packet_matches_captured(self):
        # Captured from the vendor helper at idle (usage 8%, 3753 MHz, 59 C) —
        # see RESEARCH.md. At idle even the cosmetic bytes line up exactly.
        pkt = a.build_packet(8, 3753, 59)
        self.assertEqual(len(pkt), a.REPORT_LEN)
        self.assertEqual(pkt[:13].hex(), "1008080ea93b000000080502f0")
        self.assertEqual(pkt[13:], bytes(a.REPORT_LEN - 13))  # zero-padded tail

    def test_header_and_reserved_bytes(self):
        pkt = a.build_packet(0, 0, 0)
        self.assertEqual(pkt[0], a.REPORT_ID)      # report id 0x10
        self.assertEqual(pkt[1], 0x08)             # constant packet type
        self.assertEqual(pkt[6:9], b"\x00\x00\x00")  # reserved

    def test_usage_is_byte2_rounded_and_clamped(self):
        self.assertEqual(a.build_packet(8, 0, 0)[2], 8)
        self.assertEqual(a.build_packet(8.6, 0, 0)[2], 9)    # rounds
        self.assertEqual(a.build_packet(150, 0, 0)[2], 100)  # clamp high
        self.assertEqual(a.build_packet(-5, 0, 0)[2], 0)     # clamp low

    def test_mhz_is_bytes3_4_big_endian(self):
        # (mhz, hi, lo) — validated against HWiNFO + the on-screen photo in RESEARCH.md
        for mhz, hi, lo in [(3753, 0x0e, 0xa9), (3810, 0x0e, 0xe2),
                            (3697, 0x0e, 0x71), (3963, 0x0f, 0x7b),
                            (4344, 0x10, 0xf8)]:
            pkt = a.build_packet(0, mhz, 0)
            self.assertEqual((pkt[3], pkt[4]), (hi, lo), f"mhz={mhz}")
            self.assertEqual((pkt[3] << 8) | pkt[4], mhz, f"mhz={mhz}")

    def test_mhz_clamped_to_uint16(self):
        pkt = a.build_packet(0, 70000, 0)
        self.assertEqual((pkt[3], pkt[4]), (0xff, 0xff))

    def test_temp_is_byte5_rounded_and_clamped(self):
        self.assertEqual(a.build_packet(0, 0, 59)[5], 59)
        self.assertEqual(a.build_packet(0, 0, 59.6)[5], 60)    # rounds
        self.assertEqual(a.build_packet(0, 0, 300)[5], 0xff)   # clamp

    def test_hot_or_busy_styling_flag(self):
        self.assertEqual(a.build_packet(10, 3000, 50)[12], 0xf0)  # normal
        self.assertEqual(a.build_packet(10, 3000, 83)[12], 0xf9)  # hot (temp >= 80)
        self.assertEqual(a.build_packet(99, 3000, 50)[12], 0xf9)  # busy (usage >= 90)

    def test_all_byte_values_fit_in_a_byte(self):
        for u, m, t in [(0, 0, 0), (100, 65535, 255), (50, 4200, 72), (37, 3333, 61)]:
            for b in a.build_packet(u, m, t):
                self.assertTrue(0 <= b <= 255)


class CpuUsageTest(unittest.TestCase):
    def test_half_busy(self):
        # dtotal=100, didle=50 -> 50%
        self.assertAlmostEqual(a.cpu_usage_pct((100, 100), (200, 150)), 50.0)

    def test_zero_delta_is_zero(self):
        self.assertEqual(a.cpu_usage_pct((100, 50), (100, 50)), 0.0)

    def test_fully_busy(self):
        # dtotal=100, didle=0 -> 100%
        self.assertAlmostEqual(a.cpu_usage_pct((0, 0), (100, 0)), 100.0)

    def test_result_is_clamped_0_100(self):
        self.assertEqual(a.cpu_usage_pct((100, 0), (50, 0)), 0.0)  # negative dtotal


class EnvIntervalTest(unittest.TestCase):
    def setUp(self):
        self._saved = os.environ.get("AW5D_INTERVAL")

    def tearDown(self):
        if self._saved is None:
            os.environ.pop("AW5D_INTERVAL", None)
        else:
            os.environ["AW5D_INTERVAL"] = self._saved

    def test_default_when_unset(self):
        os.environ.pop("AW5D_INTERVAL", None)
        self.assertEqual(a._env_interval(), a.DEFAULT_INTERVAL)

    def test_reads_env_value(self):
        os.environ["AW5D_INTERVAL"] = "3"
        self.assertEqual(a._env_interval(), 3.0)

    def test_invalid_falls_back_to_default(self):
        os.environ["AW5D_INTERVAL"] = "not-a-number"
        self.assertEqual(a._env_interval(), a.DEFAULT_INTERVAL)


class ParseArgsTest(unittest.TestCase):
    def test_default_command_is_run(self):
        self.assertEqual(a.parse_args([]).command, "run")

    def test_all_commands_recognized(self):
        for cmd in ("run", "doctor", "list", "self-update"):
            self.assertEqual(a.parse_args([cmd]).command, cmd)


class RunOnceTest(unittest.TestCase):
    """`--once` must always terminate (regression: it used to hang forever with no device)."""

    def setUp(self):
        import signal
        self._sig = (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM))
        self._orig = {n: getattr(a, n) for n in
                      ("find_hidraw", "find_cpu_temp_input", "read_cpu_times", "read_avg_mhz")}
        # Deterministic sensors so the tests don't depend on the host.
        a.find_cpu_temp_input = lambda: None
        a.read_cpu_times = lambda: (1000, 500)
        a.read_avg_mhz = lambda: 3000

    def tearDown(self):
        import signal
        for name, fn in self._orig.items():
            setattr(a, name, fn)
        signal.signal(signal.SIGINT, self._sig[0])
        signal.signal(signal.SIGTERM, self._sig[1])

    def test_once_returns_failure_when_no_device(self):
        a.find_hidraw = lambda *_a, **_k: None  # cooler unplugged
        rc = a.run(a.parse_args(["run", "--once", "--interval", "0.05"]))
        self.assertEqual(rc, 1)  # returns (does NOT hang) with a failure code

    def test_once_dry_run_returns_zero(self):
        rc = a.run(a.parse_args(["run", "--once", "--dry-run", "--interval", "0.05"]))
        self.assertEqual(rc, 0)  # one frame "sent" in dry-run, then exits cleanly


if __name__ == "__main__":
    unittest.main()
