from memorylog.ui import hosts

BASE = "# Copyright\r\n127.0.0.1 localhost\r\n# 127.0.0.1 memorylog.local\r\n"


def test_add_and_remove_entry_preserves_other_lines():
    assert not hosts.has_entry(BASE, "memorylog.local")  # commented line does not count
    added = hosts.with_entry(BASE, "memorylog.local")
    assert added.startswith(BASE)
    assert added.endswith("127.0.0.1\tmemorylog.local\t# memorylog\r\n")
    assert hosts.has_entry(added, "MemoryLog.local")
    assert hosts.with_entry(added, "memorylog.local") == added  # idempotent
    assert hosts.without_entry(added, "memorylog.local") == BASE


def test_entry_without_trailing_newline_and_lf_files():
    text = "127.0.0.1 localhost\n10.0.0.5 nas"
    added = hosts.with_entry(text, "memorylog.local")
    assert added == text + "\n127.0.0.1\tmemorylog.local\t# memorylog\n"


def test_user_lines_are_never_removed_and_conflicts_detected():
    text = "127.0.0.1 memorylog.local\n10.0.0.9 other.local  # memorylog\n"
    assert hosts.has_entry(text, "memorylog.local")
    assert hosts.without_entry(text, "memorylog.local") == text  # not tagged by us
    assert hosts.conflicting("10.0.0.9 memorylog.local\n", "memorylog.local") == ["10.0.0.9"]


def test_write_hosts_rewrites_in_place(tmp_path):
    path = tmp_path / "hosts"
    path.write_bytes(b"127.0.0.1 localhost\r\n# a much longer comment line here\r\n")
    hosts.write_hosts("127.0.0.1 localhost\r\n", path)
    assert hosts.read_hosts(path) == "127.0.0.1 localhost\r\n"
