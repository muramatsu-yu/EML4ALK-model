"""Redraw the two adopted reaction-activity maps from saved fit-level tables."""


def main():
    from .build_differential_activity_map import main as draw_activity_maps

    draw_activity_maps()


if __name__ == "__main__":
    main()
