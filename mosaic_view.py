#!/usr/bin/env python3

from mosaic_core import decode_items, load_cfg, run_menu, save_cfg


def menu_key(cfg):
    k = input(f"Ключ (сейчас: {cfg['key']}; пусто = не менять): ").strip()
    if k and not any(ch.isspace() for ch in k):
        cfg["key"] = k
        save_cfg(cfg)
        print("Ключ сохранён.")


def main():
    cfg = load_cfg()
    run_menu("MOSAIC AR — расшифровка", decode_items(cfg) + [("Ключ", lambda: menu_key(cfg))])


if __name__ == "__main__":
    main()
