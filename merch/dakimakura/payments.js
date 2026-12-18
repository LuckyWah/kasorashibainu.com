const paymentAssets={"Visa":"visa.svg","Mastercard":"mastercard.svg","American Express":"americanexpress.svg","Discover":"discover.svg","Apple Pay":"applepay.svg","Google Pay":"googlepay.svg","PayPal":"paypal.svg","Alipay":"alipay.svg","WeChat Pay":"wechatpay.svg","UnionPay":"unionpay.svg","JCB":"jcb.svg"};
const paymentCopy={
es:{"home": "Inicio", "contact": "Contacto", "gallery": "Galería", "purchase": "Comprar", "paymentKicker": "Pago", "paymentTitle": "Formas de pago", "paymentIntro": "Los métodos disponibles dependen del país de envío y del dispositivo. Las opciones finales se confirman en el pago seguro.", "note": "Las carteras digitales aparecen solo en dispositivos compatibles. Los métodos dependen de su disponibilidad y activación en Stripe o PayPal."},
  en:{home:"Home",contact:"Contact",gallery:"Gallery",purchase:"Purchase",paymentKicker:"Payment",paymentTitle:"Ways to pay.",paymentIntro:"Available methods are matched to your shipping country and device. The final options are confirmed securely at checkout.",note:"Card wallets appear only on compatible devices. Payment methods remain subject to Stripe or PayPal eligibility and account activation."},
  ja:{home:"ホーム",contact:"お問い合わせ",gallery:"ギャラリー",purchase:"購入",paymentKicker:"お支払い",paymentTitle:"ご利用可能な決済方法",paymentIntro:"選択した地域と端末に合う決済方法を表示します。最終的な選択肢は安全な決済画面で確認されます。",note:"カード系ウォレットは対応端末でのみ表示されます。決済方法はStripeまたはPayPalの審査・有効化状況によって異なります。"},
  ko:{home:"홈",contact:"문의",gallery:"갤러리",purchase:"구매",paymentKicker:"결제",paymentTitle:"결제 방법",paymentIntro:"선택한 지역과 기기에 맞는 결제 수단을 표시합니다. 최종 결제 수단은 안전한 결제 화면에서 확인됩니다.",note:"카드 지갑은 지원되는 기기에서만 표시됩니다. 결제 수단은 Stripe 또는 PayPal의 자격 및 계정 활성화 상태에 따라 달라질 수 있습니다."},
  "zh-Hant":{home:"首頁",contact:"聯絡",gallery:"相片",purchase:"購買",paymentKicker:"付款",paymentTitle:"付款方式",paymentIntro:"系統會依所選地區與裝置顯示適合的付款方式，最終選項以安全結帳頁面為準。",note:"行動錢包僅會在相容裝置上顯示。付款方式仍須符合Stripe或PayPal資格並在商家帳戶中啟用。"},
  "zh-Hans":{home:"首页",contact:"联系",gallery:"相册",purchase:"购买",paymentKicker:"付款",paymentTitle:"付款方式",paymentIntro:"系统会根据所选地区与设备显示适合的付款方式，最终选项以安全结账页面为准。",note:"支付宝和微信支付需在Stripe商家账户中启用并通过资格审核；银联卡的显示也取决于账户和结账条件。"}
};
function paymentClass(method){return method.toLowerCase().replace(/[^a-z]+/g,"-").replace(/^-|-$/g,"")}
function updatePayments(key){
  const words=paymentCopy[key]||paymentCopy.en;
  document.querySelectorAll("[data-payment-copy]").forEach(element=>element.textContent=words[element.dataset.paymentCopy]);
  const flag=document.querySelector("#paymentFlag"),name=document.querySelector("#paymentMarket"),logos=document.querySelector("#paymentLogos"),note=document.querySelector("#paymentNote");
  if(!logos)return;
  flag.hidden=true;name.textContent="International";note.textContent=words.note;
  const methods=["Visa","Mastercard","American Express","Apple Pay","Google Pay","PayPal"];
  logos.replaceChildren(...methods.map(method=>{const badge=document.createElement("span");badge.className=`payment-logo payment-${paymentClass(method)}`;const symbol=document.createElement("img");symbol.src=`assets/payments/${paymentAssets[method]}`;symbol.alt=method;symbol.title=method;badge.appendChild(symbol);return badge}));
}
const paymentPicker=document.querySelector("#language");
if(paymentPicker){paymentPicker.addEventListener("change",event=>updatePayments(event.target.value));updatePayments(paymentPicker.value||localStorage.getItem("kousuke-language")||"en")}
window.addEventListener("kousuke:language",event=>updatePayments(event.detail.language));
