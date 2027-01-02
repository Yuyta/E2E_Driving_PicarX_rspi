/* 画面の言葉の切り替え。日本語の文を鍵に、英語の辞書から引く（決まりは src/i18n/__init__.py） */
"use strict";

/**
 * 画面の文を、今の言語にする。tr("保存") と tr`${n} 件` の2つの書き方ができる。
 * 辞書（TEXTS）は、サーバーが texts.js として渡す。日本語の時は空で、書いた文をそのまま出す。
 * @param {string | TemplateStringsArray} text
 * @param {...any} values
 * @returns {string}
 */
function tr(text, ...values) {
  const key = typeof text === "string" ? text : text.reduce((all, part, i) => `${all}{${i - 1}}${part}`);
  const found = Object.hasOwn(TEXTS, key) ? TEXTS[key] : key;
  if (typeof text === "string") return found;
  // {0} は値、{0|item|items} は値が 1 の時とそれ以外の時の語
  return found.replace(/\{(\d+)(?:\|([^|{}]*)\|([^|{}]*))?\}/g, (_, i, one, many) =>
    one === undefined ? String(values[i]) : String(values[i]) === "1" ? one : many);
}
tr.language = document.documentElement.lang;
/**
 * 使う場所で英語の形が変わる語。「モデル」は、表の見出しでは Model、ページの名前では Models
 * @param {string} text
 * @param {string} use 使う場所。辞書の鍵は「モデル（ページ）」の形
 * @returns {string}
 */
tr.as = (text, use) => (Object.hasOwn(TEXTS, `${text}（${use}）`) ? TEXTS[`${text}（${use}）`] : tr(text));

// index.html に書いた文
if (tr.language !== "ja") {
  const texts = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (texts.nextNode()) {
    const text = texts.currentNode.nodeValue.trim();
    const shown = texts.currentNode.parentElement?.closest("nav a") ? tr.as(text, "ページ") : tr(text);
    if (text) texts.currentNode.nodeValue = texts.currentNode.nodeValue.replace(text, () => shown);
  }
  for (const name of ["title", "aria-label", "placeholder"]) {
    document.querySelectorAll(`[${name}]`).forEach((el) => el.setAttribute(name, tr(el.getAttribute(name))));
  }
}
// 切り替えのボタンは、今の言葉が読めない人のためにあるので、切り替えた後の言葉で書く
const languageButton = document.getElementById("language-toggle");
languageButton.lang = tr.language === "ja" ? "en" : "ja";
languageButton.title = tr.language === "ja" ? "Switch to English" : "日本語に切り替え";
/** @type {HTMLElement} */ (languageButton.querySelector("span")).textContent = tr.language === "ja" ? "English" : "日本語";
