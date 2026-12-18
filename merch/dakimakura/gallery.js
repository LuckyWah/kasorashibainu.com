const galleryCopy={
es:{"productName": "Funda dakimakura de Kousuke", "home": "Inicio", "gallery": "Galería", "purchase": "Comprar", "contact": "Contacto", "terms": "Términos", "region": "Idioma", "site": "este sitio web"},
  en:{productName:"Kousuke Daki Cover",contact:"Contact",home:"Home",gallery:"Gallery",purchase:"Purchase",terms:"Terms",region:"Region"},
  ja:{productName:"光佑 抱き枕カバー",contact:"お問い合わせ",home:"ホーム",gallery:"ギャラリー",purchase:"購入",terms:"利用規約",region:"地域"},
  ko:{productName:"코우스케 다키마쿠라 커버",contact:"문의",home:"홈",gallery:"갤러리",purchase:"구매",terms:"이용약관",region:"지역"},
  "zh-Hant":{productName:"光佑抱枕套",contact:"聯絡",home:"首頁",gallery:"相片",purchase:"購買",terms:"服務條款",region:"地區"},
  "zh-Hans":{productName:"光佑抱枕套",contact:"联系",home:"首页",gallery:"相册",purchase:"购买",terms:"服务条款",region:"地区"}
};
const galleryPicker=document.querySelector("#language");
function applyGalleryMarket(lang){const words=galleryCopy[lang]||galleryCopy.en;document.documentElement.lang=lang;galleryPicker.value=lang;document.title=`${words.gallery} · ${words.productName}`;document.querySelectorAll("[data-gallery-copy]").forEach(element=>element.textContent=words[element.dataset.galleryCopy])}
galleryPicker.addEventListener("change",event=>applyGalleryMarket(event.target.value));
applyGalleryMarket(localStorage.getItem("kousuke-language")||"en");
window.addEventListener("kousuke:language",event=>applyGalleryMarket(event.detail.language));
