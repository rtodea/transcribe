def add_timestamp(result_line: dict[str, (str, list[int])])->str:
    if "timestamp" not in result_line or result_line["timestamp"][0] is None or result_line["timestamp"][1] is None:
        return ""

    timestamp_a_hours = int(result_line["timestamp"][0] / 3600)
    timestamp_a_minutes = int((result_line["timestamp"][0] % 3600) / 60)
    timestamp_a_seconds = int(result_line["timestamp"][0] % 60)
    timestamp_a_minutes_prefix = "" if timestamp_a_minutes > 9 else "0"
    timestamp_a_seconds_prefix = "" if timestamp_a_seconds > 9 else "0"

    timestamp_b_hours = int(result_line["timestamp"][1] / 3600)
    timestamp_b_minutes = int((result_line["timestamp"][1] % 3600) / 60)
    timestamp_b_seconds = int(result_line["timestamp"][1] % 60)
    timestamp_b_minutes_prefix = "" if timestamp_b_minutes > 9 else "0"
    timestamp_b_seconds_prefix = "" if timestamp_b_seconds > 9 else "0"

    return (f"{timestamp_a_hours}:{timestamp_a_minutes_prefix}{timestamp_a_minutes}:{timestamp_a_seconds_prefix}{timestamp_a_seconds}"
            f" - "
            f"{timestamp_b_hours}:{timestamp_b_minutes_prefix}{timestamp_b_minutes}:{timestamp_b_seconds_prefix}{timestamp_b_seconds}"
            f" : "
            f"{result_line['text']}")
