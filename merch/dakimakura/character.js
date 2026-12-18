const characterCopy={
es:{"kicker": "Descripción del personaje", "intro": "Kousuke es un Inugami diseñado por Ichihi. El primer kanji de su nombre significa «luz» y el segundo, «bendición». Su arma es una katana y se mueve a la velocidad del rayo gracias al poder del relámpago.", "sideA": "Cara A", "sideB": "Cara B", "fabric": "Detalle del tejido"},
  en:{kicker:"Character description",intro:"Kousuke is an Inugami designed by Ichihi. The first kanji in his name means “light,” while the second means “blessing.” His weapon is a katana, and he moves at lightning speed with the power of lightning.",sideA:"Side A",sideB:"Side B",fabric:"Fabric detail"},
  ja:{kicker:"キャラクター紹介",intro:"光佑はイチヒさんがデザインした犬神です。名前の最初の漢字は「光」、二つ目の漢字は「祝福」を意味します。武器は刀で、雷の力により電光石火の速さで動きます。",sideA:"A面",sideB:"B面",fabric:"生地の詳細"},
  ko:{kicker:"캐릭터 소개",intro:"코우스케는 Ichihi가 디자인한 이누가미입니다. 이름의 첫 번째 한자는 ‘빛’을, 두 번째 한자는 ‘축복’을 뜻합니다. 무기는 카타나이며, 번개의 힘으로 번개처럼 빠르게 움직입니다.",sideA:"A면",sideB:"B면",fabric:"원단 디테일"},
  "zh-Hant":{kicker:"角色介紹",intro:"光佑是由 Ichihi 設計的犬神。名字中的第一個漢字意為「光」，第二個漢字意為「祝福」。他的武器是武士刀，並能藉由雷電之力以閃電般的速度移動。",sideA:"A面",sideB:"B面",fabric:"布料細節"},
  "zh-Hans":{kicker:"角色介绍",intro:"光佑是由 Ichihi 设计的犬神。名字中的第一个汉字意为“光”，第二个汉字意为“祝福”。他的武器是武士刀，并能借助雷电之力以闪电般的速度移动。",sideA:"A面",sideB:"B面",fabric:"面料细节"}
};
function updateCharacterCopy(lang){const words=characterCopy[lang]||characterCopy.en;document.querySelectorAll("[data-character-copy]").forEach(element=>element.textContent=words[element.dataset.characterCopy])}
const characterPicker=document.querySelector("#language");
if(characterPicker){characterPicker.addEventListener("change",event=>updateCharacterCopy(event.target.value));updateCharacterCopy(characterPicker.value||localStorage.getItem("kousuke-language")||"en")}
window.addEventListener("kousuke:language",event=>updateCharacterCopy(event.detail.language));
