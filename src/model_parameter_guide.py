"""Model parameter tables with automatic first-run generation.

The embedded defaults and historical tuning configurations come from the project's
previous parameter documentation. Loading them does NOT re-run hyperparameter tuning.
"""
from pathlib import Path
import base64
import zlib
import pandas as pd

# Snapshot of the project's documented model parameters and configuration matrix.
# Existing files are preserved. Missing files are recreated automatically.
_EMBEDDED = {
    'ALL_MODEL_CONFIGURATIONS.csv': ('c-rlq>u%$?7018#DTsVnWB|pL@6HDMVP`u#3v_mO&;)3KVi7PBZL876D@wWSpg<p@PuM5v|B$k5PwZH}$&N%M@x+cr@%(s59{$NQ4kB0hmJ@|TZ<NM7@uCpVf=LvLFtH{)=7C5=Y&~#46_zW8JoS@X{Y(lTJLB7!ha)^mc#=vh7F?o;SY&^c>0}bciN5}J5=Rdr<e?+1Bn`cAH22D%K3(7ZZ2d*w!BS8BD7wGn&b`&P>HC)`VY*o1PT$D>%tE}3((qc_W|LSvcu^|xMk!&8WON756^t`jDLt9MFy@7mlnVPj6}UAUMls{Q&tl=EaZGQZyLgFkk`$&~F=q@TQD2sfJ;@%U)OS%v5=U-|%X!GS>v{x_`+2Dsz6eLjn2D!}h`j)%Hmsi_XB-O@9J6oOwKEPpcbwkg*?IHwvj6Ui{UjcFz<oXvOrREigPphRR{LFUFU<KDs)f5G2`Y4@%=f88PIbKqc%t~^R8UV>Oavan#D88w84Zz0tKFjSvoFn_#qbO3b^d*}6!O^*5gG1FMpv`3=c42bYJR~SKH-j+JYTUSir7#*GF3PW_%nWUMLhIiROqTd2RwX6<s5Pu!5(<*DaT-O8YaM{-UsKPYsgX-d-A?<wjSYoPda12G<<FxO`<fh>_$`nz&K_%+T9iO$diPGBMByxSi49xWT8O!BM%&<K2ZFjyCRbj12WfxXX5sZ4~O_gvT^jt9>s#k#$rOfE=<&wl8r<NqkQiVK^5{j0dw&v!SFiv9yprpfzM%TcFKq6qdTi{03`_Ev+d^GqutUhZM)6R{b=-VDbm~@qY3;5_QouokfluG$rYR4Lpj~=sps4SBsr6WPXfZ7FQ%6&bh(2{KYGmHI*BkwU<83fj?|d(=wU1fRXd6ae3IRz?nt1I{}uNNIGpo6S6I8{W4)s*ZpnPB*P-vTF9rLwc;dmthks(sn);-sX=TnwB*Vx<mxcACn7bZ%pO64Z-es{Q=APy~j-zxmrjeGA&cTBVmP|x7k+ixteXpHJe&$bJkOnMF0~%S-J#(WbTw-crm<2G{O>pO-@{53`O7f%x!<e7>0wxaJ1ui6$XfmOzX&@BjUen^}@1BSo40XcAW1eIqLlmQIZQH`^45tP9b{E)^G2vy|q)b)n+L&Ti%pj#Z;RN-i#<u$ST8sR{BB<%btj``f#yjCF4(P6MHVg{<A@XKZFkQjfFpa@3&hCRj6LT)b0NNHz(hD^vmqm+t5;fBOKMfkzXAG#gS)yi>L8;KLC#W|jMN4MC+}<l}a5LX?$hkIu3SV*A-Lno`=3^SmDpsj~e0(28GO@zjtcORjJe^tv{OJ~NO2(&CrKi!|?c%I<I<&m-7FYZ3?W6EU<K%Q|Ceu5q=AF~2l7rb$Rq6Kb8DZK9)eIrxt<Qrymmj}QA9aw4r65MRPK&<Rj`Y`9QZg(W-6&vm9qY6hcj8FWlp4C83f)lAIN~US77zD$)Kjb{X$A~1IjVS9jr}z1o@a9*Vr7&;_rlN*JD5kchQ$;qOVmV8Z#6+gjHx@2?@nXN{C=K3PiU2jsp}SNW7y|fKXPA+>~VqckKPj=|2`IK>Z6&_Mcg2;f~U~!`)NV+7qwo)QUw7SB9r;%X4!366#BF#o4Zc0%M#hJ&ffE}%R`>duNk`U*#G|X-|1q5<rTLS3`CRQ<MU?`pJ8g%xE5~g3h9l)EfD3C<Q9a`37*LV?=PGPizi=){X@@3)9Hl*Luf$jFwzrT&!JiG3IT=Glpe<-gneu}V>hgi=`%|BhJ8Rh0iPZY369;?aHQ}lZpIsQ2*=U;_6q}!EF3K8ZWE3GJF$kTD(}5o7&?9gBuideLg@yvr!GT9xOkfi#$u0Djs(k2tW06Y_==6cYqo3}KqSM;>>?H@o+2zDgn{5oadEbEU){qLA3@@fZi4`g6uA*feBLvn=#C2W9)uN0{j<dUv+LhejuyWVag6F?q>Z(Vq^y|^!0hMi57V_#9?1JNsL;Ep3RvI#KtA#f`<Nnbf>Wu^(tD>CLep_0vt=7Qr&U=lmmOnTSXv`3EuBntrc%wxROtAD;?io($p<G>r)&X#GWE$<x2I5}Q&~EGU9Y99$L7G+Kem!eJNV~ZCSt<6_Hu#mmt2LpqtZwhK|oF+;Z(E=r3fetq#)53PhRq@2HL4|Omgy-o|`zSrzG9!ved{u)d#5)HdYMW2Mz^SftxLGTl7V|mg~wlAi~r;XISQFfZb52s^l1ymZYRkRSV~t3eWWRRTK_x@5|M*-LTu;*<({H!cF@XLHK%%8sEb$xHH$x<YHIs4nYWdtyJPJ%hcbgpYRbTb4hCly_g8p?iB6ZOx0c;%4Hr1z-f3qRxg(G1AHkLX|}Q+)mjedlNZpgj6{E@fAkie?(IZ{j}Z2ZXcguu!HvXjbq6dOsQYky&o(MVd^7?x*}!fLy85BW@)LHWwTD?RP*GbR$Hmd37Qa;s-=jw{DwnWk9c#W{J%T?l$%xhvO7a#g-!zpocTu+>U02oYXuw{G8as2#MwMmAuGFR|F7T9MJ2OAuKh3uOzSe8GKOMjwRQhPJ=5&^3t6^skWJ;_1%II_UsYO%D@Iv<)fPq1<C*Q-%$LDM|yHMD^-uN2}UkTw@jnEeJ+(zii#l^vh7?o#_FxLn@>jSfzNI$P~tD*YyDi0$76`?fKfH2yAE49|6q@I^Ayk&KWZgTOuL}X4>Z9Kpu)+Z*f&^0Hiw!&skP;CLtoSfP#&bpkKT2I29lq${X%n7Mtu*#OVU#*PMv^QzGstDPIjI6VIUCawACs`LVyY@PDAxgCtrwb9Pz9Ri91|vi7O0eFC42z?wu)JIxLhUr=;%KTSBrmo6*Vr3*B){H#{;*y>)|ORSFaDhKbUZTbTLx>-X#{ejiATXxj7f&4aJE>!v-IrBew_d<XFA<^9pG04<eN7v8J~U5CodIDsbp};$UxYq%-e?6oNnCjUG@j9%Rzh4y=>cG%g8rxS2&)cyTFv>ctg*bGW@4)k!`<ihwi0%Y+nvqZM)NMcH4IEvUS;gRZYHm+xqb<RF%2P>h^Cm2{DOyPHabcPE=NYJ})ZYoRo~5_fTgXc_c7=*`;HymXP%<Q6tg#EQ=q$1Bpdn*EW3D?tVL+sdI1Kj{0gfSyO*g`ti%jw!bNqvQ^^^tG8T7wqMbaZ%$n~o;KPjhUdV9MuQB<>c1_YrONS5nOgCJSya-9G_zKt(cRXjr9yGj?(_zigPz?TblZc$WpA}^d~-@laXxn_$cXLKEUIEKdzUG6rD)t+CK}(ADibfb1UvyX(G}U&$h8u&9>Y&r6n;5mD=W4HQdA9ojmr`B-~Gav6Mp-RcBj*}2hDcB-|P3<on<QU&9QagmjU){aA;bs?k?lPIvF_kh_@~LzVx8Z#-mHU_1;}zRagPu1xxKT;ay-=O(kB+BJb1}=G5^aPaPNGY|bC=2+*8F-U**MlYAhsbvvD0go!z)d;~`{CzdzGcC53@YpP{VF>lwLRXfjI&|Gt}xwvOk_Kb5u0OqvwX1vU~=i;pDa{_t|5OWrKe=OIi<Tr6D^h1TuL~nwq2B)Jp!BN|D(wji4>WS$U3_gTo3ea5kH$B{5D|5^#>WxoP$3iW3MaJ_YpwFwyc<FI}Q2^MwRqA{6x-`Tyb-mS7N41-+%R$G!?6upqI<Q?D@Fl0b`@LrG((ZTqgHET}8#K)+?}ei%r8P|zj)s>8%bX|Q^*niLO;!0r=w*;Bd(WT@n`(F5y-cVleMY`a5GxMW_q#R)o2_oQ*S7nEsvWE^)zu1ZZ=A|${4&W@_XvNP6svjezf6L2dnBy}Mm{X|E(gulpwsHT{ak@EK-M|IpbWls-ft<LZ-qB&N@rQSou1MOS8bbUJAl*vVp1v&no>~!v&pE~jh{)V*oB_Sr#KAPx}{STKw`2f%6CJPOtB%gW&0u|Kc0Q*SZrXiCOUDmx1tlzHWCm-!@J0RUMyZ_GDoH%UCb6G5-u$B30wv$DpI3g6lBw|7t&f>kCR%Oqqq7L=_}XPch=)WBVQJ=`PCJ?lqPkmU6kv}7+|<svaVi1UCoN47286Y=Q`d;S45zpUOH3@nY5CfuvI0iq?olPsid%9R5quinEfWDWFuTAqogpZ`XrRR&co!B><y*)Pxd!t^kR#m@D9)$$tKx=MQxKwHegiMT$1GoOe)DyQ%N>&6q8AEXu>9uWS2yeEruDBM^Z{2$>uFn-!ziVS(z-7<7AO+-clxsWOtCu_DY(qWt$~xoKPN}?;uQ<ie}Sfant1M7zii_L=_x$v&krpoyEwrlx}0PYYxY>g2^>oaWJ_xhjz3Yq}FT&#$?v)0isE)*%6@0tJ#gCNvk<1-g<94l?}MEdsbzGG&wZ~25eGl7ITtJa!tvfS7Op^N+f9#ZuY~`q~08waD6}1#H8aK^TSO{V$LD?nG~Jlr|1-IE0e6VCxF%aFc_1-b1+}2!N<dxq@II<GwD5BK&#^?$C#9#(nA9CSu$I)s(cdAR#ePq%UqbmptUeeiqM`?gw}k*y~zbCo(r^hlqTs%C;jXltjX@#G`nZ-O;Ck2p1ngc`8vDi>+HQrDxa9MPhutm=VUT)_SvkpOSL%!ypztUIfTLWOrAN2>%6HfnL`k$ZaT~%XjL=s<q)JQo#3)hV0F%9*(b+3Z<ZX4V`Vo|4o0kYn=A(-S+xzArJ()~^j?81'),
    'MODEL_CONFIGURATION_MATRIX.csv': ('c-pm-%TB{E5JmU>3h(250V^H_7OjeC7VN5NJWVY*<1ikhmaoSSK`2rs`eKoZtc>m%-#cl&L8og^8{0$%v7WT=#J2VmSxY2K&8lPnfdo{e1`(vbD|86l0%_oSYXxhGjCzBR-z!U9l*w#a&GiFrAUe_H2~!c3RM99)20KiJ#O?JXxPU`-L0Y|dp53c}?-3Jr^7eG+eUQ_&cFkH>u#OH`Wyu0}f=u8F2Tds0JC|<Q4_Y3CMCuVE(d~ZC){I9~g_42OF&bNo=P=e?ux)HYtLkN{^J6S0+ti{<2vFZ<p9#AC$))`JDiz180j9LgdtuZoknycrVqOP5J~76ST5#ws+q`s%mp|U99OEcJb-|d+VJpjH6YVLN>i?q)XHEGV)(L*}j4OkVGUniKaLzPeGF-n*'),
}


def ensure_parameter_files(root=None):
    """Create missing data/model_inputs configuration CSVs; keep existing ones intact."""
    root = Path(root if root is not None else '.').expanduser().resolve()
    folder = root / 'data' / 'model_inputs'
    folder.mkdir(parents=True, exist_ok=True)
    for filename, encoded in _EMBEDDED.items():
        target = folder / filename
        if not target.exists():
            contents = zlib.decompress(base64.b85decode(encoded))
            target.write_bytes(contents)
    return folder


def ensure_justification_report(root=None):
    """Create the documented parameter rationale report only when missing.

    This is a static methodology report, not a tuning result.
    """
    root = Path(root if root is not None else '.').expanduser().resolve()
    target = root / 'artifacts' / 'reports' / 'PARAMETER_JUSTIFICATIONS.csv'
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        payload = 'c-oy;+iu%N5Pdh`e;D{7Z~$7+#j>3Uc}be4K$D<=^Hv1JiX4(#kz8hXX-Nt4?>)1;$cpQ_>5DCqdzmxm%$ZT6tg6_vjZ)53Tl)A;l`TikE8n_kTkK=s)*KrfXL=W5X<^dXa>kbHgrmBx*y^O)6+6?~gilXOV>WA*Y@)?9`c>~Z#RqCE-)Yl2a_pQowZjv0r&A_H3BGFQx%Q;%ruA6!rIiaPGnQ0YlI5heRu(9m6xws*Tgz@mNulao*E#t@JKCDIOmT*{CT+1@)uhr?d)%kW@zjfw>)aQ_y9Uu$ICT>JW|G1(4z~1+Zj++YY0<9n?R@s)#r5+Q{l;5WsZ!-kj3~+pozJK9#q;P7YyLtwlyag4*h>Q1^V)d8YBZ;mSyPc}kvi+1pPsa}_AXk?qff|e8lAl{5^m|}{q3g@ROmG2`a%d`N>rl~?e{D4#!$vv3Y)1?dwfdSW*VW?X?R_!dJpJ{W#yRel+{WoBHPv;Aj3Ly7xs8bnAL7GIeQxTYwePv`~mdYfZDMTLO}qIzRj)#+12Iuv(uB*n#Qy~noedTR$&Y4e8J?r?PxF=)!bSoEaz>Bz`rVCEFxzJ08<V2eYq!<W%%HzFk9O4kt!@hUk;zbPDeS{j1%=&MsBE70x!j12gJ8l-zg;cPTd1FyL<}jg=@fYrjr5lpHo0vEI$Kki6=FZ8e80fr_<>Gd1Ti#U;*)1Y8#1!9KNh**cmAN(&}UbphArU!w7O+@~|~P8|ikX*^WyagE~PKf!;jS%~qox>X2t{z%Z@bG-v4icidGeQ2km3*vtO`8}O#{fO7GfN|TdIRLMxgTKS}i1sEjoK;OJmRa1g}RNcUMmy4*UR`O6A4f!JW+^SRyx9k94xQobJrMqku*0gycULgs&2OR|eyJC~V=tQ(S3N>WNMa#jhKB%3p+KS+AQV7uJcyFT|{EJ{UsLe)-J0!kpV5CBoN7a>mvf)n17&vm?G>z<*x@F;SI8NScwiEhjpa@?m-<O85I9seYV9RulY<0?Rk)6d7$lxc)0QJT#AuXryu}5s`F_wSnw!Z@SW1V#vUM-d{#i);zfRr^@6gt3lpR>2eNQd`yO<RSE<uU+)pg|}qQr#JSFlyPMC~Gai+d*fkII|e)io{G|<r<dPAb$`A?&44#+7-xAh`g;PFk?<|nGf!D^BC%fmVJGC0(8p4MB`0#(`h%5d)q(m9TnF7ag>E+4<dyrwHD)&CYS02>^VW($v$Hxz3ReoDH2C&9n|7RTX$7xaG{P()tj@fad*`*u`RSH%ZQIb<3UB;&0Vof4lyPMc35`XAPBK~iO$eq`lvQVrY`rB=v}+Vs%P{TIdsffCfS*aQpV$~sy9bxo_7-f5`*>=9zARY-!75A**uzEeeam-#)6|h2nE$~U)M-hG`pGhc5z7V+87t2x6Jp_2~BV%r6yHZ@(y_n7BC=`Ubhlu!T+UMh!b{a$=lIx#i%FIn}Q_;@6fwYxpi>FtEW_xTS#{{olYi~(<vm+4Jz;Sq*A*W`t(IKwDwPkoWi3+`1hg)#$Fp^xS_&>!v~osd*QBc+K)wh9G9GwGxRr~OqQo7yL=r#Xike|AK-0)V<0<L$-Nv2q7|)SBDMIWG#ctV(U4@7Lwyd`Tn7)*mCSN1lhn|8I<@!o0d-qH4q#MJNCQTR&|_vYI82WlOr`4><6oJ^Th@8uhf0m!!?-}UYs&DiZ5m_c_Vu15e3j>zEu`z};6c(M!vQM_B7sGz!}I||{!h6^if8jq0CV_9yLO?$A?}-HZ;Q9`L^783^af8E{ok5x*A7FLHjoO*W?{Wo%zeRhMxdRMY79+~sTn4CcSw1-LfS|u$S1KJTu|;lJxQR`03=@TC9bFO^fLY@D624li=zeKKZG^T>ixj_qw8aM>nl5fE`J&X$c#%>ty2Xrnhfr8_I@rFkX>}_BVOEtYsL|Ctkd3oE&`e#=TdZ-(B<Iv@+;%sRE_E536US>se{^Q(R_I<bQp3PUCs|#XEEax1}bmpat_^E<75n}Qyu0>%p=yIkXe2oY}oZ<3FHD#sW4E4Avv^LDdqEiegH2xLwp)}4_+kwRVQH_cNh)aa8(1@Nmp{ue|pS#$kHV$=5N7R5pw'
        target.write_bytes(zlib.decompress(base64.b85decode(payload)))
    return target


def parameter_justifications(root=None):
    """Load or create the methodology table used by Notebook 07."""
    return pd.read_csv(ensure_justification_report(root), keep_default_na=False)


def parameter_table(model, configuration='Default', root=None):
    folder = ensure_parameter_files(root)
    df = pd.read_csv(folder / 'ALL_MODEL_CONFIGURATIONS.csv', keep_default_na=False)
    match = df[(df['model'] == model) & (df['configuration'] == configuration)]
    if match.empty:
        raise ValueError(f'Unknown model/configuration: {model} / {configuration}')
    return match.copy()


def model_matrix(root=None):
    folder = ensure_parameter_files(root)
    return pd.read_csv(folder / 'MODEL_CONFIGURATION_MATRIX.csv', keep_default_na=False)
